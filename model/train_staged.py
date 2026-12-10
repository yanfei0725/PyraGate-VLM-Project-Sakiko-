#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PyraGate Sakiko - 阶段感知训练器（16000 步总序列，适配当前 7900XT / Adafactor / 离线 CFG-A）

与蓝图的关键差异（按现状修正，不是照搬）：
  1. 优化器保持 Adafactor（4B 全参 AdamW 光动量就要 ~32GB，21GB 卡装不下）；
     只加 weight_decay 参数，不引入 bitsandbytes 依赖。
  2. 阶段/lr/loss/数据集由全局步号调度，不再依赖 --teacher-dir 全局开关；
     蒸馏读 preencode_teacher.py 产出的离线 .pt（v_teacher），教师不进训练进程。
  3. checkpoint 默认不自动删除；只有显式 --prune 才清理，且阶段末版本单独永久保存。
  4. 数据集缺失时直接报错，绝不静默退化成随机 latent。
  5. --until-step 可先只跑当前能跑的段（例如 4000），不必等 DS3/DS4/教师缓存齐备。

全局阶段（步号为 1-based，含端点）：
  P1     1..4000     自监督 DS1        lr 2e-4 -> 1.5e-4（前 400 步 warmup）
  P2  4001..7000     离线蒸馏 DS2      lr 1.5e-4 -> 1.2e-4
  P3  7001..14000    28 轮 x (200 步 DS3 自监督 + 50 步 DS2 蒸馏回炉)
  P4 14001..15000    1000 步 DS3 自监督收尾，lr 6e-5 -> 4e-5
  P5 15001..16000    1000 步 DS4 二次元专项，lr 2e-5 -> 1e-5

退出码：0 正常 / 42 OOM / 43 周期重启（由守护脚本拉起续训）。
"""
import math
import os

# 2026-12-03 死机修复：device 0 是核显，其显存来自系统 RAM。必须在 import torch
# 之前隐藏，避免默认设备分配把系统内存吃满。1 = RX 7900 XT。
os.environ.setdefault("HIP_VISIBLE_DEVICES",
                      os.environ.get("PYRAGATE_CUDA_DEVICE", "1"))

# ===== ROCm / MIOpen 调优：必须在 import torch 之前（与 train_backbone.py 一致）=====
# 2026-12-03：本机 ROCm + HGConvGLU 3x3 depthwise conv 的 bf16 回退路径，
# expandable_segments 疑似触发 NaN。PYRAGATE_NO_EXPANDABLE=1 可关闭做验证。
if os.environ.get("PYRAGATE_NO_EXPANDABLE") != "1":
    os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
# ROCm Triton：改善 AMD GPU 上 kernel 调度与异步拷贝；不改变数值。
# 必须在 import torch / 首次编译 Triton kernel 之前设置。
os.environ.setdefault("TRITON_HIP_USE_BLOCK_PINGPONG", "1")
os.environ.setdefault("TRITON_HIP_USE_ASYNC_COPY", "1")
# ROCm SDPA 若被 AOTriton 实验路径拖慢可达 12x；显式开启以拿到正常 kernel。
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
_MIOPEN_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "miopen_cache")
os.makedirs(_MIOPEN_DB, exist_ok=True)
os.environ.setdefault("MIOpenFindDbPath", _MIOPEN_DB)
os.environ.setdefault("MIOpen_FIND_DB", "1")
os.environ.setdefault("MIOpen_CACHE_MODE", "Normal")
os.environ.setdefault("AMD_LOG_LEVEL", "0")
os.environ.setdefault("HSA_ENABLE_SDMA", "1")
os.environ.setdefault("ROCM_USE_FLUSH_DEFER", "1")
# 2026-11-25: Flash/Triton/torch.compile 默认把缓存写 C:。本机 C 盘只有 300GB
# 且曾被 Triton 编译与临时文件写满；训练进程统一重定向到 K，避免再次拖垮系统盘。
_CACHE_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache"))
_cache_dirs = {
    "TRITON_CACHE_DIR": os.path.join(_CACHE_ROOT, "triton"),
    "TORCHINDUCTOR_CACHE_DIR": os.path.join(_CACHE_ROOT, "torchinductor"),
    "TORCH_EXTENSIONS_DIR": os.path.join(_CACHE_ROOT, "torch_extensions"),
    "TEMP": os.path.join(_CACHE_ROOT, "tmp"),
    "TMP": os.path.join(_CACHE_ROOT, "tmp"),
}
for _k, _v in _cache_dirs.items():
    os.makedirs(_v, exist_ok=True)
    os.environ.setdefault(_k, _v)

import argparse
import glob
import gc
import json
import math
import os as _os
import random
import re
import subprocess
import sys
import threading
import time
import zlib
from collections import namedtuple, deque
from collections.abc import Sequence


def _env_flag(name: str, default: bool) -> bool:
    """环境布尔开关。未设置取 default；显式 0/off/false/no 关闭，其余开启。

    2026-12-05：NaN 防护（GRAD_SANITIZE / NAN_HALT）原先默认关，非有限
    梯度只打印丢步；现改为默认开，需要复现历史行为时显式置 0。
    """
    v = _os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "off", "false", "no")


# 2026-12-09 前向输出自动清洗（用户亲订）：关键前向输出后擦掉 NaN/Inf，
# 避免一个坏元素让整个 micro/loss 变 NaN、NAN-HALT 停机浪费整段训练。
# 关键：posinf/neginf 必须显式给 0.0 —— torch 默认把 posinf 换成 fp32 max
# (3.4e38)，后续任何平方运算都会再次溢出成 inf，等于没擦。
# 只清洗、不静默：记录全局累计次数与最近一次 step/micro/异常元素数，
# 且异常比例超过阈值时仍交给上层 NAN-HALT（防止模型整体崩坏还在硬训）。
_FWD_SANITIZE_TOTAL = 0
_FWD_SANITIZE_LAST = None


def _sanitize_forward_output(t, step, micro, tag="pred"):
    """把前向输出里的 NaN/±Inf 就地擦成 0；返回 (可能同一个) tensor。

    默认开；PYRAGATE_FWD_SANITIZE=0 回滚到旧行为（不清洗，交给 NAN-HALT）。
    异常比例 > PYRAGATE_FWD_SANITIZE_ABORT_FRAC（默认 0.5）时不清洗，
    返回原 tensor 让上层照常触发 NAN-HALT（半张输出都坏了不该硬训）。
    """
    global _FWD_SANITIZE_TOTAL, _FWD_SANITIZE_LAST
    if not _env_flag("PYRAGATE_FWD_SANITIZE", True):
        return t
    if not torch.is_tensor(t) or not (t.is_floating_point() or t.is_complex()):
        return t
    finite = torch.isfinite(t)
    n_bad = int((~finite).sum().item())
    if n_bad == 0:
        return t
    frac = n_bad / max(1, t.numel())
    try:
        abort_frac = float(_os.environ.get("PYRAGATE_FWD_SANITIZE_ABORT_FRAC", "0.5"))
    except ValueError:
        abort_frac = 0.5
    if frac > abort_frac:
        # 异常过半：不掩盖，让 loss 检查照常 NAN-HALT
        return t
    _FWD_SANITIZE_TOTAL += 1
    _FWD_SANITIZE_LAST = (int(step), int(micro), tag, n_bad, round(frac, 6))
    if _FWD_SANITIZE_TOTAL <= 20 or _FWD_SANITIZE_TOTAL % 50 == 0:
        print(f"[fwd-sanitize] step={step} micro={micro} tag={tag} "
              f"bad={n_bad}/{t.numel()} ({frac:.4%}) "
              f"total={_FWD_SANITIZE_TOTAL} last={_FWD_SANITIZE_LAST} "
              "(擦成0, posinf/neginf=0.0)", flush=True)
    # 显式 posinf/neginf=0.0，避免默认 fp32-max 在平方后再次溢出
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


# 2026-11-29 统一频谱后端：默认 DCT（实数）/ WPT（局部高频），
# 设 SAKIKO_SPECTRUM_BACKEND=fft 可一键回退旧 FFT 路径做归因对照。
_SPECTRUM_BACKEND = os.environ.get("SAKIKO_SPECTRUM_BACKEND", "wpt").lower()

# 注意：torch 与训练依赖延迟到真正开训前导入；--dry-run 全程不 import torch，
# 遵守项目红线（避免初始化 ROCm context 吞掉数 GB 虚拟地址）。

def list_pt(d):
    return sorted(glob.glob(os.path.join(d, "*.pt"))) if d else []


_TOKEN_MASK_WARNED: set = set()


def _warn_token_mask_missing(text_emb_dir) -> None:
    """token_mask 缺失只告警一次：不静默回退，也不刷屏。"""
    key = str(text_emb_dir)
    if key in _TOKEN_MASK_WARNED:
        return
    _TOKEN_MASK_WARNED.add(key)
    print(f"[semantic-token][warn] {key} 缺 token_mask 字段；"
          f"Refiner/交叉注意力本轮退化为全 token 口径（不屏蔽 padding）。"
          f"修复：python tools/backfill_token_mask.py --dir {key}", flush=True)


def _merge_pt(*dirs):
    files = []
    for d in dirs:
        if d:
            files.extend(list_pt(d))
    return files


def _interleave(a, b):
    """按 1:1 交错两个列表（保留兼容）。"""
    out = []
    n = max(len(a), len(b))
    for i in range(n):
        if i < len(a):
            out.append(a[i])
        if i < len(b):
            out.append(b[i])
    return out


class MixedFiles(Sequence):
    """确定性比例混采序列：每 period 个样本里 a 占 a_per、b 占 b_per。
    按 idx 连续取也能保持比例，不依赖随机状态；9f:13f=1:2 即 a_per=1,b_per=2。"""

    def __init__(self, a, b, a_per=1, b_per=2):
        self.a = list(a)
        self.b = list(b)
        self.a_per = max(1, int(a_per))
        self.b_per = max(0, int(b_per))
        self.period = self.a_per + self.b_per
        self._len = self.period * max(len(self.a), len(self.b), 1)

    def __len__(self):
        return self._len

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += self._len
        if i < 0 or i >= self._len:
            raise IndexError(i)
        block, pos = divmod(i, self.period)
        if pos < self.a_per:
            return self.a[(block * self.a_per + pos) % len(self.a)]
        k = pos - self.a_per
        return self.b[(block * self.b_per + k) % len(self.b)]


class SourceBalancedFiles(Sequence):
    """按「源视频」而不是按「文件」配平的非对称采样器（2026-11-23）。

    背景：9f 池 700 条与 13f 池的前 700 个源视频完全重叠，13f 另有 1283 个
    独有源。旧的 1:3 文件级混采让这 700 个源同时吃到 9f+13f（约 1.94 倍暴露），
    另外 1283 个源只有 13f（相对饿死）。

    本采样器每个唯一源每轮固定 total_slots 个槽：
      - 有 9f 的源：前 nine_slots 个槽给 9f，其余给 13f；
      - 只有 13f 的源：全部给 13f。
    默认 3 个 9f + 1 个 13f ⇒ 9f 样本占比 26.5%（接近原 25%，token 占比约 21%），
    但每个源的总曝光严格相等，不再有源被撑死/饿死。
    """

    def __init__(self, a, b, nine_slots=3, total_slots=4, shuffle_seed=0):
        self.nine = {}
        self.thirteen = {}
        for p in a:
            self.nine.setdefault(_src_key(p), []).append(p)
        for p in b:
            self.thirteen.setdefault(_src_key(p), []).append(p)
        self.sources = sorted(set(self.nine) | set(self.thirteen))
        if shuffle_seed:
            random.Random(int(shuffle_seed)).shuffle(self.sources)
        self.shuffle_seed = int(shuffle_seed)
        self._orders = {}
        self.nine_slots = max(0, min(int(nine_slots), int(total_slots)))
        self.total_slots = max(1, int(total_slots))
        self._len = self.total_slots * max(len(self.sources), 1)

    def _order(self, slot: int):
        """每个槽位（即每轮遍历）换一次源顺序，避免固定课程长期复现。"""
        order = self._orders.get(slot)
        if order is None:
            order = list(self.sources)
            rng = random.Random((self.shuffle_seed or 1) + slot * 1000003)
            rng.shuffle(order)
            self._orders[slot] = order
        return order

    def __len__(self):
        return self._len

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += self._len
        if i < 0 or i >= self._len:
            raise IndexError(i)
        slot, pos = divmod(i, len(self.sources))
        src = self._order(slot)[pos]
        if src in self.nine and slot < self.nine_slots:
            return self.nine[src][0]
        return self.thirteen[src][0]



def _parse_ratio(s):
    """'a:b' -> (a,b)，用于 ds1 与 extra 的确定性混采比例。"""
    parts = str(s).split(":")
    if len(parts) != 2:
        raise ValueError(f"ratio 必须是 a:b，收到 {s!r}")
    return max(1, int(parts[0])), max(0, int(parts[1]))


def _src_key(path):
    """按源视频路径做 holdout 分组：同一视频的 9f/14f 片段要一起留出，避免泄漏。"""
    try:
        rec = torch.load(path, map_location="cpu", weights_only=False)
        src = rec.get("src", path) if isinstance(rec, dict) else path
        return str(src)
    except Exception:
        return path


def _split_holdout(files, ratio):
    """确定性 5% 留出：crc32(src) 取模，不依赖随机状态，resume 后划分不变。"""
    if ratio <= 0:
        return list(files), []
    cut = int(round(float(ratio) * 10000))
    keep, hold = [], []
    seen = {}
    for p in files:
        if p not in seen:
            seen[p] = zlib.crc32(_src_key(p).encode("utf-8")) % 10000
        (hold if seen[p] < cut else keep).append(p)
    return keep, hold


class ShuffledFiles(Sequence):
    """固定种子 shuffle 的只读序列：make_batch 仍按 idx % len 取样本，
    但实际顺序由启动时按 seed 生成一次的置换决定，resume 可复现。"""

    def __init__(self, files, seed=0):
        self.files = list(files)
        self.order = list(range(len(self.files)))
        if seed:
            random.Random(int(seed)).shuffle(self.order)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        return self.files[self.order[i]]


class GroupedFiles(Sequence):
    """按 data_gate 的 σ/场景组轮转，避免把 2200 条直接混成一个随机池。

    groups: {group_name: [paths]}；组内用固定 seed 打散，组间按轮转顺序交错。
    这样每个组被等权遍历，batch 内也不会长期被“人物/高 σ”单一组垄断。
    """

    def __init__(self, groups, seed=0):
        self.groups = {str(k): list(v) for k, v in groups.items() if v}
        self.group_names = sorted(self.groups)
        if not self.group_names:
            raise ValueError("GroupedFiles: no non-empty groups")
        for name in self.group_names:
            if seed:
                rng = random.Random(int(seed) + zlib.crc32(name.encode("utf-8")))
                rng.shuffle(self.groups[name])
        self.order = []
        max_len = max(len(self.groups[g]) for g in self.group_names)
        for i in range(max_len):
            for g in self.group_names:
                if i < len(self.groups[g]):
                    self.order.append(self.groups[g][i])
        self._len = len(self.order)

    def __len__(self):
        return self._len

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += self._len
        if i < 0 or i >= self._len:
            raise IndexError(i)
        return self.order[i]


def apply_data_gate(files, report_path, strict=False, seed=0):
    """按 data_gate JSON 的 kept 组过滤，并返回 GroupedFiles。"""
    if not report_path or not os.path.isfile(report_path):
        raise FileNotFoundError(f"data-gate report missing: {report_path}")
    report = json.loads(open(report_path, "r", encoding="utf-8").read())
    kept = report.get("kept") or {}
    if not kept:
        raise SystemExit(f"[data-gate] {report_path} 没有 kept 组，拒绝启动")
    by_name = {os.path.basename(p): p for p in files}
    groups, missing = {}, []
    for gname, items in kept.items():
        paths = []
        for it in items:
            name = os.path.basename(str(it.get("file", "")))
            p = by_name.get(name)
            if p is not None:
                paths.append(p)
        if paths:
            groups[gname] = paths
        else:
            missing.append(gname)
    if not groups:
        raise SystemExit(f"[data-gate] {report_path} 的 kept 文件在 ds2 目录里一个都对不上")
    under = report.get("missing_or_underfilled") or []
    print(f"[data-gate] report={report_path} kept={report.get('n_kept')} "
          f"rejected={report.get('n_rejected')} groups={len(groups)} "
          f"matched={sum(len(v) for v in groups.values())}/{len(files)}", flush=True)
    if under:
        msg = f"[data-gate] underfilled_groups={len(under)} (e.g. {under[:3]})"
        if strict:
            raise SystemExit("DATA_GATE_FAILED: " + msg)
        print(msg + "  [warn only; pass --data-gate-strict to fail]", flush=True)
    if missing:
        print(f"[data-gate] kept groups with no matching ds2 files: {missing[:5]}", flush=True)
    return GroupedFiles(groups, seed=seed)


# ---------------------------------------------------------------------------
# 2026-11-26: ds1 每批采样统计落盘（--data-gate-report-dir）；口径复用 data_gate.py
# ---------------------------------------------------------------------------
def _pct_sorted(sorted_vals, p):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 6)


def _merge_hist(dicts):
    out: dict[str, int] = {}
    for d in dicts:
        for k, v in (d or {}).items():
            out[k] = out.get(k, 0) + int(v)
    return out


def _merge_counter(dicts):
    out: dict[str, int] = {}
    for d in dicts:
        for k, v in (d or {}).items():
            out[k] = out.get(k, 0) + int(v)
    return out


class DataGateBatchReporter:
    """ds1 每批采样统计：σ 分桶分布 + 质量分分位 + 来源计数，jsonl 追加落盘。

    口径全部复用 model/data_gate.py：σ 分桶边界 ``SIGMA_BINS``/``_sigma_bin``，
    质量分 ``_quality``（std/spatial_grad/temporal_motion/flat_ratio/border_flat_ratio）。
    纯 CPU、不调用任何 RNG；每条记录写完即 flush，不阻塞训练主路径。
    """

    QUALITY_METRICS = ("std", "spatial_grad", "temporal_motion",
                       "flat_ratio", "border_flat_ratio")

    def __init__(self, out_dir, rollup_every=50):
        self.dir = os.path.abspath(str(out_dir))
        os.makedirs(self.dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.dir, "batches.jsonl")
        self.rollup_every = max(1, int(rollup_every))
        self.batch_no = 0
        self._rollup_buf: list[dict] = []
        self._rollup_index = 0
        self._fh = open(self.jsonl_path, "a", encoding="utf-8")

    @staticmethod
    def _import_gate():
        try:
            from . import data_gate as _dg  # type: ignore
        except Exception:
            import data_gate as _dg  # type: ignore
        return _dg

    @staticmethod
    def _src_key(path):
        """best-effort 读 pt 内 src 字段；失败退回文件名。不参与 RNG。"""
        if not path:
            return ""
        try:
            import torch as _torch
            obj = _torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(obj, dict) and obj.get("src"):
                return str(obj["src"])
        except Exception:
            pass
        return os.path.basename(str(path))

    def record(self, step, batch_id, dataset, file_path, sigma_vec, x0):
        dg = self._import_gate()
        sigmas = [float(v) for v in
                  sigma_vec.detach().float().reshape(-1).cpu().tolist()]
        sigma_stats = dg._sigma_stats_ext(sigmas) if sigmas else {}
        q_rows: list[dict] = []
        x0c = x0.detach().float().cpu()
        for i in range(x0c.shape[0]):
            q_rows.append(dg._quality(x0c[i:i + 1]))
        quality: dict[str, dict] = {}
        for m in self.QUALITY_METRICS:
            vals = [r[m] for r in q_rows if m in r]
            if vals:
                vs = sorted(vals)
                quality[m] = {
                    "mean": round(sum(vals) / len(vals), 6),
                    "p25": _pct_sorted(vs, 0.25),
                    "p50": _pct_sorted(vs, 0.50),
                    "p75": _pct_sorted(vs, 0.75),
                }
        src = self._src_key(file_path)
        src_id = os.path.splitext(os.path.basename(src))[0].split("_")[0] if src else ""
        record = {
            "step": int(step),
            "batch_id": int(batch_id),
            "dataset": str(dataset),
            "n_samples": len(sigmas),
            "file": os.path.basename(str(file_path)) if file_path else None,
            "sigma": sigma_stats,
            "quality": quality,
            "sources": {src_id or "unknown": 1},
        }
        self._write(record)
        self._rollup_buf.append(record)
        if len(self._rollup_buf) >= self.rollup_every:
            self._flush_rollup()

    def _write(self, record):
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def _flush_rollup(self):
        if not self._rollup_buf:
            return
        rows = self._rollup_buf
        quality_mean = {}
        for m in self.QUALITY_METRICS:
            vals = [r["quality"][m]["mean"] for r in rows if m in r["quality"]]
            if vals:
                quality_mean[m] = round(sum(vals) / len(vals), 6)
        agg = {
            "rollup_index": self._rollup_index,
            "n_batches": len(rows),
            "batch_range": [rows[0]["step"], rows[-1]["step"]],
            "n_samples": sum(r["n_samples"] for r in rows),
            "sigma_histogram": _merge_hist([r["sigma"].get("histogram", {}) for r in rows]),
            "sources": _merge_counter([r["sources"] for r in rows]),
            "quality_mean": quality_mean,
        }
        self._rollup_index += 1
        self._rollup_buf = []
        rp = os.path.join(self.dir, f"rollup_{self._rollup_index:04d}.json")
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(agg, f, ensure_ascii=False, indent=2)

    def close(self):
        try:
            self._flush_rollup()
            if not self._fh.closed:
                self._fh.close()
        except Exception:
            pass


# 探针：每步参数位移 q/step、master-bf16 差、峰值显存、步耗时（--probe-qlog，默认关）
_PROBE_NAMES = (
    "patchify.weight", "head.head.weight",
    "full_head.final_proj.weight", "full_head.pre_proj_scale",
    "enc_blocks.0.attn.qkv.weight", "enc_blocks.11.attn.qkv.weight",
    "dec_blocks.0.attn.qkv.weight", "dec_blocks.11.attn.qkv.weight",
)


class ProbeQLog:
    """可选遥测：只在 --probe-qlog 给目录时构造；关闭时主路径零开销。"""

    def __init__(self, out_dir):
        self.dir = os.path.abspath(str(out_dir))
        os.makedirs(self.dir, exist_ok=True)
        self._fh = open(os.path.join(self.dir, "probe.jsonl"), "a", encoding="utf-8")
        self.ref: dict[str, torch.Tensor] = {}
        self.ref_dim1: set[str] = set()
        self._audit_written = False

    def snapshot(self, model):
        params = dict(model.named_parameters())
        self.ref = {}
        self.ref_dim1 = set()
        for n in _PROBE_NAMES:
            if n in params:
                self.ref[n] = params[n].detach().float().flatten().clone()
                if params[n].dim() <= 1:
                    self.ref_dim1.add(n)

    @staticmethod
    def _vram_mb():
        try:
            return (round(torch.cuda.max_memory_allocated() / 1e6, 3),
                    round(torch.cuda.max_memory_reserved() / 1e6, 3))
        except Exception:
            return None, None

    @staticmethod
    def _group(d_parts, q_parts, moved, total):
        if d_parts:
            d_all = torch.cat(d_parts)
            q_all = torch.cat(q_parts)
            return {
                "numel": total,
                "delta_l2": float(d_all.norm().item()),
                "delta_rms": float(d_all.pow(2).mean().sqrt().item()),
                "delta_quanta_mean": float(q_all.mean().item()),
                "moved_frac": moved / max(1, total),
            }
        return {"numel": 0, "delta_l2": 0.0, "delta_rms": 0.0,
                "delta_quanta_mean": 0.0, "moved_frac": 0.0}

    def record_step(self, step, step_time, sr_master, model, skip_update):
        try:
            from bf16_sr import bf16_quantum
        except Exception:
            from .bf16_sr import bf16_quantum  # type: ignore
        params = dict(model.named_parameters())
        agg = {"d": [], "q": [], "moved": 0, "total": 0}
        grp = {"dim1": {"d": [], "q": [], "moved": 0, "total": 0},
               "weight": {"d": [], "q": [], "moved": 0, "total": 0}}
        for n, ref in self.ref.items():
            p = params.get(n)
            if p is None:
                continue
            cur = p.detach().float().flatten()
            d = cur - ref
            q = bf16_quantum(ref)
            qd = d.abs() / q.clamp_min(1e-38)
            mv = int((d.abs() > 0).sum().item())
            t = d.numel()
            bucket = grp["dim1"] if n in self.ref_dim1 else grp["weight"]
            for g in (agg, bucket):
                g["d"].append(d)
                g["q"].append(qd)
                g["moved"] += mv
                g["total"] += t
        master_diff = None
        if sr_master is not None and sr_master.enabled:
            md_parts, ma_parts = [], []
            for _, src, master in sr_master.pairs:
                a = master.detach().float().flatten()
                b = src.detach().float().flatten()
                md_parts.append((a - b).abs())
                ma_parts.append(a - b)
            if md_parts:
                md = torch.cat(md_parts)
                ma = torch.cat(ma_parts)
                master_diff = {"max_abs": float(md.max().item()),
                               "mean_abs": float(md.mean().item()),
                               "l2": float(ma.norm().item())}
        rec = {
            "step": int(step),
            "skip_update": bool(skip_update),
            "step_time_s": round(float(step_time), 4),
            "tracked_tensors": len(self.ref),
            "tracked_numel": agg["total"],
            "delta_l2": self._group(agg["d"], agg["q"], agg["moved"], agg["total"])["delta_l2"],
            "delta_rms": self._group(agg["d"], agg["q"], agg["moved"], agg["total"])["delta_rms"],
            "delta_quanta_mean": self._group(agg["d"], agg["q"], agg["moved"], agg["total"])["delta_quanta_mean"],
            "moved_frac": self._group(agg["d"], agg["q"], agg["moved"], agg["total"])["moved_frac"],
            "groups": {k: self._group(v["d"], v["q"], v["moved"], v["total"])
                       for k, v in grp.items()},
            "master_bf16_diff": master_diff,
            "vram_alloc_mb": self._vram_mb()[0],
            "vram_reserved_mb": self._vram_mb()[1],
        }
        if sr_master is not None and sr_master.enabled and not self._audit_written:
            rec["sr_audit"] = sr_master.audit()
            self._audit_written = True
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self):
        try:
            if not self._fh.closed:
                self._fh.close()
        except Exception:
            pass


# 2026-12-04 后段加固守卫（全部由 env 显式开启，默认零影响）
_GUARD = {
    "skip_streak": 0,
    "last_skip_step": -1,
    "lr_scale": 1.0,
    "trd_scale": 1.0,
    "last_route": None,
    "route_samples": [],
    "route_stage_base": None,
    "route_stage_idx": -1,
}


def _load_runtime():
    global torch, build_model, make_batch, _atomic_save
    global load_text_tokens, _set_bsa_step, _bsa_sched
    global count_parameters, freeze_spectral_power_iteration, reinit_linear_teacher_spectrum
    global is_gate_param, promote_gate_params_fp32
    global sampled_token_corr_loss, patch_mean_pearson_corr_defect, corr_defect_penalty
    global x0_fourier_band_loss, x0_band_energy_ratios, split_frequency_bands
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch as _torch
    # 2026-12-08 WSL 硬修复：HIP context 必须在 train_backbone/sakiko/fused_ops
    # 的 import 链之前建立，否则这些模块 import 期间的 Triton/allocator 初始化
    # 会把 context 置于坏状态，之后第一次 torch.empty（Conv3d 权重）抛
    # hipErrorInvalidValue。严格 A/B（同 env 独立进程）：
    #   torch -> train_backbone -> warm  = CUDA error: invalid argument
    #   torch -> warm -> train_backbone  = OK（含 nn.Conv3d(...).cuda()）
    # 默认开；回滚 PYRAGATE_CUDA_WARMUP=0 恢复旧顺序以做对照。
    if str(os.environ.get("PYRAGATE_CUDA_WARMUP", "1")).strip().lower() not in (
            "0", "false", "no", "off") and _torch.cuda.is_available():
        try:
            _early_warm = _torch.zeros(1, device="cuda")
            del _early_warm
            _torch.cuda.synchronize()
            print("[cuda-warmup] early HIP context established before runtime imports "
                  "(回滚: PYRAGATE_CUDA_WARMUP=0)", flush=True)
        except Exception as _ewe:
            print(f"[cuda-warmup][warn] early warm failed: {_ewe}", flush=True)
    from train_backbone import build_model as _build_model
    from train_backbone import make_batch as _make_batch
    from train_backbone import load_text_tokens as _load_text_tokens
    from train_backbone import _atomic_save as _atomic
    from sakiko import count_parameters as _count
    from sakiko import freeze_spectral_power_iteration as _freeze
    from sakiko import reinit_linear_teacher_spectrum as _reinit
    from sakiko import is_gate_param as _is_gate, promote_gate_params_fp32 as _promote
    # STIV 在 main() 作用域内导入（此处 _load_runtime 不复用）
    from speed_compile import maybe_compile as _maybe_compile
    from speed_compile import env_enabled as _compile_env_enabled
    from full_gated_head import sampled_token_corr_loss as _corr_scalar
    from full_gated_head import patch_mean_pearson_corr_defect as _patch_corr_defect
    from full_gated_head import corr_defect_penalty as _corr_penalty
    from x0_fourier_band_loss import x0_fourier_band_loss as _x0_fourier
    from x0_fourier_band_loss import x0_band_energy_ratios as _x0_band_ratios
    from x0_fourier_band_loss import split_frequency_bands as _split_bands
    from isara.bsa_attention import set_global_step as _set_bsa_step
    from isara.bsa_attention import AnnealedSparsitySchedule as _BsaSched
    _bsa_sched = _BsaSched()
    torch = _torch
    if os.environ.get("SAKIKO_DETECT_ANOMALY", "0") == "1":
        torch.autograd.set_detect_anomaly(True)
        print("[debug] autograd anomaly detection ON", flush=True)
    build_model, make_batch, _atomic_save = _build_model, _make_batch, _atomic
    load_text_tokens = _load_text_tokens
    count_parameters = _count
    freeze_spectral_power_iteration, reinit_linear_teacher_spectrum = _freeze, _reinit
    is_gate_param, promote_gate_params_fp32 = _is_gate, _promote
    sampled_token_corr_loss = _corr_scalar
    patch_mean_pearson_corr_defect = _patch_corr_defect
    corr_defect_penalty = _corr_penalty
    x0_fourier_band_loss = _x0_fourier
    x0_band_energy_ratios = _x0_band_ratios
    split_frequency_bands = _split_bands
    return torch


def _split_param_groups(items, n_chunks):
    """按 numel 尽量均衡切组；Adafactor foreach 按 group 批量执行，分块可压低临时峰值。"""
    n_chunks = max(1, int(n_chunks))
    if n_chunks == 1 or len(items) <= 1:
        return [[p for _, p in items]]
    total = sum(p.numel() for _, p in items)
    target = max(1, (total + n_chunks - 1) // n_chunks)
    groups, cur, cur_n = [], [], 0
    for _, p in items:
        pn = p.numel()
        if cur and cur_n + pn > target and len(groups) < n_chunks - 1:
            groups.append(cur)
            cur, cur_n = [], 0
        cur.append(p)
        cur_n += pn
    if cur:
        groups.append(cur)
    return groups


def make_optimizers(model, args, param_source=None):
    # 2026-12-09 语义注入器优化器修复（默认开、可回滚）：
    # 让 semantic_token_injector.* 全体走 AdamW（new_module 组），
    # 而不是落进主 Adafactor 被 eps2 钳死。详见该分支处注释。
    # 回滚：PYRAGATE_SEM_ADAMW=0。
    _SEM_ADAMW = str(os.environ.get("PYRAGATE_SEM_ADAMW", "1")).strip().lower() not in (
        "0", "false", "no", "off")
    # 2026-12-10 PL-X 优化器归属（默认开、可回滚）：
    # PL-X 四组件 20 个参数张量落主 Adafactor 会被 foreach 的按张量固定开销拖慢
    # （实测 7.433ms vs AdamW 0.282ms，26.3x；与 dual_sem_head 88.2M 同因）。
    # 归入 new_module 的 AdamW 组（lr=1e-4, wd=0）——PL-X 是零/小初始化新模块，
    # 本来就该走逐元素归一化，Adafactor eps2=1e-3 还会把它们钳死。
    # 回滚：PYRAGATE_PLX_ADAMW=0（落回主 Adafactor，恢复旧行为）。
    _PLX_ADAMW = str(os.environ.get("PYRAGATE_PLX_ADAMW", "1")).strip().lower() not in (
        "0", "false", "no", "off")
    """主参数 Adafactor + 门控参数独立 AdamW（门控 fp32，绕开 eps2/bf16 冻结）。

    param_source: 可选 (name, param) 迭代器。SR-master 模式下由
    ``SelectiveSRMaster.param_source(model)`` 提供，把选中张量换成 fp32 master。
    """
    gate, main, head, head_final, band_cond, band_head, freqrouter, dual_sem = [], [], [], [], [], [], [], []
    new_module = []
    for n, p in (param_source(model) if param_source is not None
                 else model.named_parameters()):
        # repa_proj 阶段1 虽冻结，仍保留在 new_module 组里：阶段2 解冻后
        # AdamW 直接接管，不必重建优化器；冻结步内无梯度，不产生更新。
        if not p.requires_grad and "repa_proj." not in n:
            continue
        if n.startswith("dual_sem_head."):
            # 2026-11-26 实测：dual_sem_head 88.2M/24 张量放进 Adafactor 后
            # opt.step 2.45s（关掉同架构 0.40s）；挪到 AdamW 组。
            dual_sem.append((n, p))
        elif n.startswith("band_mlp."):
            # A1 只改共享 cond，1e-4 一步就能把 x0 从 0.104 抬到 0.146；
            # 必须独立更小的 lr，不能和 A3 带头共用。
            band_cond.append((n, p))
        elif n.startswith("freqrouter."):
            # FreqFormer 路由：独立 AdamW 组，lr=1e-5（比 band_cond 5e-6 略高，
            # 因为门控直接乘在注意力上，需要更快跟上；可调）。
            freqrouter.append((n, p))
        elif any(tag in n for tag in (".text_cross.", ".text_adaln.",
                                      ".sigma_adapter.", ".context_tokens.",
                                      "context_tokens.", "repa_proj.",
                                      "isara_proj.", "sara_text_align.",
                                      "style_encoder.",
                                      # 2026-12-10 PL-X 必须走 AdamW（实测根因）：
                                      # PL-X 20 个小张量落主 Adafactor，step 7.433ms；
                                      # 同参数走 AdamW 0.282ms → 26.3x。
                                      # 根因是 Adafactor foreach 按张量个数付固定开销
                                      # （20 张量 6.18ms vs 2 张量 0.94ms），与参数量无关。
                                      # 打包成 2 张量也能降到 0.901ms（8.25x），
                                      # 但归 AdamW 组更彻底且与 dual_sem_head 先例一致。
                                      # 回滚：PYRAGATE_PLX_ADAMW=0（落回主 Adafactor）。
                                      *(["plx."] if _PLX_ADAMW else []),
                                      # 2026-12-09 语义注入器必须走 AdamW（深度审计结论）：
                                      # 此前 semantic_token_injector 只靠 `.gate` 后缀让
                                      # gate 进了 AdamW，其余 35/36 张量（out_proj /
                                      # pool_proj / q_proj / refiner.* 全部）落进主
                                      # Adafactor(eps2=1e-3, wd=0.01)。
                                      # 实测 20 步同数据同 loss 对照：
                                      #   out_proj  Adafactor 0.398% vs AdamW 9.742% → 24.5x
                                      #   q_proj    Adafactor 0.400% vs AdamW 18.130% → 45.3x
                                      # 且四个张量 Adafactor 相对位移全都精确等于 0.399%
                                      # —— 步长被 eps2 下限钳死、与梯度内容无关，
                                      # 参数等于冻住。这就是 out_proj 273 步只变 0.03%
                                      # 的直接原因（不是"信号弱"，是"根本没在更新"）。
                                      # 回滚：PYRAGATE_SEM_ADAMW=0（落回 Adafactor）。
                                      *(["semantic_token_injector."]
                                        if _SEM_ADAMW else []))):
            # v3.2 新模块显式白名单：不能让它们落进主 Adafactor。低秩 Q/O、
            # σ adapter、context token、REPA projector 都是零初始化/小秩，
            # 用独立 AdamW（lr=1e-4, wd=0）保证新前缀一定会被优化器看到。
            new_module.append((n, p))
        elif n.startswith(("full_head.band_head_", "full_head.bandlr.",
                           "full_head.hf_gen.", "patch_sub.")):
            # A3 三头 + 新低秩频带头 + patch 内高频残差头 + B 子像素残差：
            # 零初始化残差，走 band_head 的 AdamW（逐元素归一化），避免
            # Adafactor eps2 把零初始化 proj 冻死。
            band_head.append((n, p))
        elif n.startswith(("full_head.high_gate.", "full_head.dualact_gate.",
                           "full_head.band_norm.", "full_head.patch_norm.")):
            # 2026-11-24 分层解耦 σ 门控 + 内嵌 Dual-Act 全部新增模块：
            # 独立 AdamW + fp32。零初始化 Rezero 放进 Adafactor 会被
            # eps2=1e-3 的 α 下限冻死（实测 4 步只挪 4e-8）。
            gate.append((n, p))
        elif n.startswith("full_head."):
            # final_proj.weight 单独成组、wd=0：全局 wd 会持续把它压回 0，
            # 这是 step600 输出幅度只有 ~3e-3 的直接推手之一。
            # A：pre_proj_scale 也归入幅值组，wd=0；L2 由 head 内的分频正则负责。
            if n in ("full_head.final_proj.weight", "full_head.pre_proj_scale"):
                head_final.append((n, p))
            else:
                head.append((n, p))
        elif n in ("sds_unify.gate", "sds_unify.gate_comm"):
            # unify 双门：fp32 + gate_lr 独立 AdamW/8bit。gate_comm 旧口径落主
            # Adafactor 会被 eps2 尺度下限冻死，显式归入门控组。
            gate.append((n, p))
        elif is_gate_param(n):
            gate.append((n, p))
        else:
            main.append((n, p))
    use_foreach = bool(getattr(args, "opt_foreach", True))
    chunks = int(getattr(args, "opt_foreach_chunks", 1)) if use_foreach else 1
    main_groups = _split_param_groups(main, chunks)
    groups = [{"params": g} for g in main_groups if g]
    if head:
        groups.append({"params": [p for _, p in head],
                       "lr": args.head_lr,
                       "weight_decay": args.head_wd,
                       "head_group": True})
    # 2026-11-25：final_proj.weight 的 RMS≈5.35e-4，Adafactor 的
    # α=max(eps2,RMS(θ)) 会把它每步压到 ~5e-7；200 步只挪 2.2e-5。
    # 输出投影必须走 AdamW（逐元素归一化），否则 Fourier/x0 梯度
    # 只能推 out_gain，推不动频谱形状。head_final 改挂 opt_gate。
    if not groups:
        # 阶段1只训 gate 模块时 main/head 都可能为空；Adafactor 不接受空
        # parameter list。放一个永不产生梯度的 dummy 参数，保证 opt 接口
        # （zero_grad/step/param_groups）仍然可用且不更新任何模型权重。
        dummy = torch.nn.Parameter(next(model.parameters()).new_zeros(1),
                                   requires_grad=True)
        groups = [{"params": [dummy], "dummy_group": True}]
    # 2026-12-09 SCALE 优化器（arXiv:2506.16659, ICML 2026，默认开、可回滚）：
    # 主参数组的 Adafactor → SCALE（列归一化 SGD，无二阶矩 state）。
    # 论文：非最后层 m=g; θ-=η·C(g)；最后层用一阶动量（head_final 已在 opt_gate
    # 里单独用 AdamW，承担"最后层"角色）；向量参数走 Adam（SCALE 内部处理）。
    # 显存：SCALE 矩阵参数无 state，实测 state 仅 AdamW 的 12.5%。
    # 回滚：PYRAGATE_USE_SCALE=0 恢复原 Adafactor。
    # ★ 2026-12-09 实测：SCALE 在本项目 state 仅省 34MB（45.17→10.95MB，4.13x），
    # 但稳态步速慢 25%（10.44→13.03s），性价比为负。原因：论文优势来自 LLM 巨型
    # LM head 的完整 m/v，而本项目 Adafactor 本来就是 factored state（极省）。
    # 故默认回归 Adafactor；SCALE 保留为实验选项 PYRAGATE_USE_SCALE=1。
    _use_scale = str(os.environ.get("PYRAGATE_USE_SCALE", "0")).strip().lower() \
        not in ("0", "false", "no", "off")
    # 2026-12-09 混合方案（默认开、可回滚）：大矩阵走 SCALE（无 state），
    # 中小参数（<OPT_HYBRID_MIN 元素）走 8bit AdamW（保留自适应、state 量化到 uint8）。
    # 实测 ≥1M 的 320 个张量占 96% 参数，是 state 主体；<1M 的 1917 个张量
    # 加起来才 4% 参数，用 8bit state 代价极小但保住它们的自适应能力。
    # 回滚：PYRAGATE_OPT_HYBRID=0（全部走 SCALE 或 Adafactor）。
    # ★ 2026-12-09 实测：混合方案是负优化（state 285MB vs Adafactor 45MB），
    # 因为小参数在 Adafactor 下是 factored state（极省），塞进 8bit AdamW 反而
    # 每参数 2 字节。故默认关闭，纯 SCALE 才是省 state 的正解（10.95MB）。
    # 仅作为 A/B 实验保留：PYRAGATE_OPT_HYBRID=1 显式开启。
    _hybrid = str(os.environ.get("PYRAGATE_OPT_HYBRID", "0")).strip().lower() \
        not in ("0", "false", "no", "off")
    _hybrid_min = int(os.environ.get("PYRAGATE_OPT_HYBRID_MIN", "1048576"))  # 1M
    _small_params = []
    if _use_scale and _hybrid:
        _big_groups = []
        for g in groups:
            big, small = [], []
            for p in g["params"]:
                (big if p.numel() >= _hybrid_min else small).append(p)
            if big:
                _ng = dict(g); _ng["params"] = big; _big_groups.append(_ng)
            _small_params.extend(small)
        groups = _big_groups
        if not groups:  # 极端：全是小参数
            groups = [{"params": [next(model.parameters())], "dummy_group": True}]
        print(f"[opt-hybrid] 大矩阵 {sum(len(g['params']) for g in groups)} 个走 SCALE "
              f"(>={_hybrid_min} elems), 小参数 {len(_small_params)} 个转 opt_gate/8bit AdamW; "
              f"回滚 PYRAGATE_OPT_HYBRID=0", flush=True)
    if _use_scale:
        try:
            from scale_optimizer import SCALE
        except ImportError:
            from .scale_optimizer import SCALE
        opt = SCALE(groups, lr=2e-4, beta=0.9, last_layer_params=None)
        print("[opt-main] SCALE (arXiv:2506.16659) 列归一化SGD, 矩阵无state, "
              "最后层交给opt_gate/head_final; 回滚 PYRAGATE_USE_SCALE=0", flush=True)
    else:
        # 2026-12-09 Adafactor8Bit（用户指定 github.com/yanfeiwong/adafactor-8bit,
        # pip adafactor8bit 0.4.6，默认开、可回滚）：
        # 把 factored second-moment 用 AL8 量化 -> state 45.17MB → 16.81MB（2.69x）。
        # 实测 20 步数值与原生逐位等价（rel_diff=0.0000，参数 scale_parameter=True 对齐）。
        # ROCm 下 CUDA JIT kernel 编译不了，强制 use_cuda_kernel=False 走 pure PyTorch
        # fallback（否则每次构造会尝试 JIT 并报 Ninja 错）。
        # 2026-12-10 用户亲订：ROCm/A 卡 8bit 走 pure-PyTorch fallback 无原生 kernel，
        # 端到端实测慢 37%（14.12s vs 10.28s）。默认改用原生 torch Adafactor；
        # 要 8bit 显式 PYRAGATE_ADAFACTOR8BIT=1（launcher --a8bit）。
        _use_a8bit = str(os.environ.get("PYRAGATE_ADAFACTOR8BIT", "0")).strip().lower() \
            not in ("0", "false", "no", "off")
        if _use_a8bit:
            try:
                from adafactor8bit import Adafactor8Bit
                # 2026-12-09 库自带调优：min_8bit_size 采用库默认 4096（原写死 0）。
                # 实测 6 种混合形状 state 28784B→26752B（省 7%）：<4096 元素的小张量
                # 量化 metadata 开销大于收益，库默认跳过它们。
                # 回滚 PYRAGATE_A8BIT_MIN_SIZE=0 回到早期"全部量化"行为。
                _a8_min = int(os.environ.get("PYRAGATE_A8BIT_MIN_SIZE", "4096"))
                # stochastic_round_writeback：库文档推荐用于 bf16 主权重，能让小于
                # bf16 间隔的极小更新累积（实测 bf16 p=1 + 1e-6 grad：50步 SR=off
                # 精确零变化 0/4096，SR=on 2974/4096 变化）。
                # 2026-12-09 用户亲订：默认开（SR=1），原因——本项目 bf16 训练且此前
                # 实测大量"非零但 245 步精确不变"的死参数，SR 能唤醒被 bf16 舍入
                # 吃掉的极小更新。代价：破坏与原生 Adafactor 逐位等价（20步 rel_diff
                # ≈0.7%），这是用户知情后的选择，不等于数值等价路径。
                # 回滚 PYRAGATE_A8BIT_SR=0 恢复逐位等价的确定性写回。
                _a8_sr = str(os.environ.get("PYRAGATE_A8BIT_SR", "1")).strip().lower() \
                    not in ("0", "false", "no", "off")
                opt = Adafactor8Bit(groups, lr=2e-4,
                                    weight_decay=args.weight_decay,
                                    eps=(args.opt_eps1, args.opt_eps2),
                                    relative_step=False,
                                    scale_parameter=True,   # 对齐原生，数值等价
                                    factored=True,
                                    quantize=True,
                                    use_cuda_kernel=False,  # ROCm 无 CUDA JIT
                                    min_8bit_size=_a8_min,
                                    stochastic_round_writeback=_a8_sr)
                print("[opt-main] Adafactor8Bit (AL8 factored state, "
                      f"min_8bit_size={_a8_min}, SR={int(_a8_sr)}, "
                      "pure-PyTorch fallback for ROCm; "
                      "回滚 PYRAGATE_ADAFACTOR8BIT=0 / "
                      "PYRAGATE_A8BIT_MIN_SIZE=0 / 实验 PYRAGATE_A8BIT_SR=1)", flush=True)
            except Exception as _a8e:
                print(f"[opt-main][warn] Adafactor8Bit 不可用({_a8e})，回退原生 Adafactor",
                      flush=True)
                opt = torch.optim.Adafactor(groups, lr=2e-4,
                                            weight_decay=args.weight_decay,
                                            eps=(args.opt_eps1, args.opt_eps2),
                                            foreach=use_foreach)
        else:
            opt = torch.optim.Adafactor(groups,
                                        lr=2e-4,
                                        weight_decay=args.weight_decay,
                                        eps=(args.opt_eps1, args.opt_eps2),
                                        foreach=use_foreach)
            print("[opt-main] Adafactor 原生 (回滚路径)", flush=True)
    opt_gate = None
    if gate or head_final or band_cond or band_head or freqrouter or dual_sem or new_module or _small_params:
        gate_groups = []
        if new_module:
            gate_groups.append({"params": [p for _, p in new_module],
                                "lr": float(args.new_module_lr),
                                "weight_decay": 0.0,
                                "new_module_group": True})
        if gate:
            gate_groups.append({"params": [p for _, p in gate],
                                "lr": args.gate_lr,
                                "weight_decay": args.gate_wd,
                                "gate_group": True})
        if head_final:
            gate_groups.append({"params": [p for _, p in head_final],
                                "lr": args.head_final_lr,
                                "weight_decay": 0.0,
                                "head_final_group": True})
        if band_cond:
            gate_groups.append({"params": [p for _, p in band_cond],
                                "lr": args.band_cond_lr,
                                "weight_decay": 0.0,
                                "band_cond_group": True})
        if band_head:
            gate_groups.append({"params": [p for _, p in band_head],
                                "lr": args.band_lr,
                                "weight_decay": 0.0,
                                "band_head_group": True})
        if freqrouter:
            gate_groups.append({"params": [p for _, p in freqrouter],
                                "lr": 1e-5,
                                "weight_decay": 0.0,
                                "freqrouter_group": True})
        if dual_sem:
            gate_groups.append({"params": [p for _, p in dual_sem],
                                "lr": 2e-4,
                                "weight_decay": 0.0,
                                "dual_sem_group": True})
        if _small_params:
            # 混合方案：从主组摘出的中小参数挂到 8bit AdamW，lr 跟随主 lr 口径。
            gate_groups.append({"params": _small_params,
                                "lr": 2e-4,
                                "weight_decay": args.weight_decay,
                                "small_params_group": True})
        _use_8bit = bool(getattr(args, "adamw8bit_gate", False))
        if _use_8bit:
            try:
                import bitsandbytes as bnb
            except Exception as _bnb_err:
                raise SystemExit(
                    f"[fatal] --adamw8bit-gate 需要 bitsandbytes，但导入失败: {_bnb_err}"
                ) from _bnb_err
            # 2026-12-06：只有真的要灌旧 fp32 动量时才需要 --reset-optim。
            # 真从头（无 --resume）、warmstart（只拷权重、不带 optimizer_state）
            # 以及从本 8-bit ckpt 自动续训（state 已是 uint8/qmap 格式）都应放行；
            # 无条件 fatal 会把合法运行锁死，也会把自动续训链打断在每段起点。
            _resume_8bit = bool(getattr(args, "_resume_gate_state_8bit", False))
            _has_legacy_optim = (bool(getattr(args, "resume", None))
                                 and not bool(getattr(args, "reset_optim", False))
                                 and not _resume_8bit)
            if _has_legacy_optim:
                raise SystemExit(
                    "[fatal] --adamw8bit-gate 续训必须搭配 --reset-optim："
                    "旧 fp32 AdamW 动量无法安全灌入 8-bit 状态。")
            if _resume_8bit:
                print("[opt-gate] 8-bit 门控优化器恢复旧 uint8/qmap 动量（自动续训）",
                      flush=True)
            else:
                print("[opt-gate] 8-bit 门控优化器从零动量启动（无旧 state 灌入）",
                      flush=True)
            opt_gate = bnb.optim.AdamW8bit(
                gate_groups, lr=args.gate_lr, weight_decay=args.gate_wd,
                betas=(0.9, 0.95), eps=1e-8, min_8bit_size=4096)
            _gate_kind = "AdamW8bit(uint8 state, >=4096 elems)"
        else:
            opt_gate = torch.optim.AdamW(gate_groups, lr=args.gate_lr,
                                         weight_decay=args.gate_wd,
                                         betas=(0.9, 0.95), eps=1e-8)
            _gate_kind = "AdamW"
        print(f"[opt-gate] {_gate_kind} n_gate={len(gate)} n_head_final={len(head_final)} "
              f"n_band_cond={len(band_cond)} n_band_head={len(band_head)} "
              f"n_freqrouter={len(freqrouter)} n_dual_sem={len(dual_sem)} "
              f"n_new_module={len(new_module)} lr={float(args.new_module_lr):.3e} "
              f"gate_lr={args.gate_lr:.1e} "
              f"head_final_lr={args.head_final_lr:.1e} "
              f"band_cond_lr={args.band_cond_lr:.1e} band_lr={args.band_lr:.1e} "
              f"gate_wd={args.gate_wd:.1e} "
              f"names={[n for n,_ in gate[:6]]}", flush=True)
    n2d = sum(1 for _, p in main if p.dim() >= 2)
    n1d = len(main) - n2d
    print(f"[opt] Adafactor n={len(main)} (2D={n2d}, 1D/vector={n1d}) "
          f"foreach={use_foreach} chunks={len(main_groups)} "
          f"factorized=internal(2D row/col, 1D scalar) "
          f"wd={args.weight_decay} eps1={args.opt_eps1:.1e} "
          f"eps2={args.opt_eps2:.1e}（门控已从主优化器排除）", flush=True)
    if head:
        print(f"[opt-head] Adafactor n={len(head)} lr={args.head_lr:.1e} "
              f"wd={args.head_wd:.1e}（独立参数组，不随主 lr 调度覆盖）", flush=True)
    if head_final:
        print(f"[opt-head-final] AdamW n={len(head_final)} lr={args.head_final_lr:.1e} "
              f"wd=0（full_head.final_proj.weight + pre_proj_scale 排除 weight decay；"
              f"不经过 Adafactor eps2/RMS 下限）", flush=True)
    return opt, opt_gate


def _build_sr_master(model, args):
    """按 --sr-master / --sr-master-budget-m / --sr-modules 建选择性 fp32 master。

    未显式开启（--sr-master 未给且 budget<=0）直接返回 None：整条 SR 路径不激活，
    训练行为与改动前逐位一致。
    """
    budget = float(getattr(args, "sr_master_budget_m", 0.0) or 0.0)
    flag_on = bool(getattr(args, "sr_master", False))
    if not flag_on and budget <= 0:
        return None
    if budget <= 0:
        budget = 300.0  # 只给了 --sr-master 未给预算时的安全默认（百万参数）
    try:  # 作为包导入（python -m model.train_staged）
        from .bf16_sr import SelectiveSRMaster
    except Exception:  # 直接脚本运行（python model/train_staged.py）
        from bf16_sr import SelectiveSRMaster
    modules = str(getattr(args, "sr_modules", "") or "").strip()
    if modules:
        prefixes = [p.strip() for p in modules.split(",") if p.strip()]
    else:
        prefixes = list(getattr(args, "sr_master_prefixes", None) or [])
    include_dim1 = bool(getattr(args, "sr_include_dim1", True))
    sr = SelectiveSRMaster(model, prefixes=prefixes, budget_m=budget,
                           include_dim1=include_dim1)
    sr.push_every = max(1, int(getattr(args, "sr_every", 1) or 1))
    print(sr.summary(), flush=True)
    if sr.enabled:
        _aud = sr.audit()
        print(f"[sr-master][audit] protected={_aud['n_selected']} "
              f"dim1={len(_aud['dim1_names'])} weight={len(_aud['weight_names'])} "
              f"skipped_dim1={len(_aud['skipped_dim1'])} "
              f"skipped_exclude={len(_aud['skipped_exclude'])} "
              f"already_fp32={len(_aud['already_fp32'])}", flush=True)
        if "full_head.pre_proj_scale" in _aud["dim1_names"]:
            print("[sr-master][audit] full_head.pre_proj_scale 已纳入 SR master 保护", flush=True)
        elif "full_head.pre_proj_scale" in _aud["skipped_dim1"] + _aud["skipped_exclude"]:
            print("[sr-master][audit] full_head.pre_proj_scale 未被保护（dim1/exclude 跳过）",
                  flush=True)
        print("[sr-master] 选中张量：优化器在 fp32 master 上累加，每步随机舍入写回 bf16；"
              "未选中张量仍原位 bf16 更新（行为不变）", flush=True)
        if not bool(getattr(args, "reset_optim", False)):
            print("[sr-master][warn] SR enabled — requires -ResetOptim：未加 --reset-optim 时，"
                  "续训旧 Adafactor/AdamW 的一阶/二阶动量与 fp32 master 参数源不一致，"
                  "启动命令必须补 --reset-optim。", flush=True)
        if sr.push_every > 1:
            print(f"[sr-master] push_every={sr.push_every}：master 每 {sr.push_every} 步 SR 写回 bf16",
                  flush=True)
    return sr


def audit_optimizer_coverage(model, opt, opt_gate, param_source=None,
                             confirm_frozen_head_final=False):
    """硬校验：每个可训参数必须恰好进入一个优化器，禁止空组。

    param_source 用于 SR-master 模式：此时优化器持有的是 fp32 master，
    校验目标也要切成同一份 (name, param) 视图，否则会把 master 判成
    "unexpected"、把模型参数判成 "missing"。
    """
    src = list(param_source(model)) if param_source is not None else list(model.named_parameters())
    trainable = {id(p): n for n, p in src if p.requires_grad}
    # REPA 阶段1：repa_proj 冻结但预留在 new_module AdamW 组（阶段2 解冻即用），
    # 以非可训身份在组内属预期，不计 unexpected。
    repa_frozen = {id(p) for n, p in src
                   if not p.requires_grad and n.startswith("repa_proj.")}
    seen, unexpected = {}, []
    for optimizer, label in ((opt, "main"), (opt_gate, "gate")):
        if optimizer is None:
            continue
        for gi, group in enumerate(optimizer.param_groups):
            if not group["params"]:
                raise RuntimeError(f"[opt-audit] empty parameter group: {label}/{gi}")
            for p in group["params"]:
                pid = id(p)
                name = trainable.get(pid)
                if name is None:
                    if pid in repa_frozen:
                        continue
                    # 唯一允许的非模型参数是显式标记的 dummy 组。
                    if not group.get("dummy_group"):
                        unexpected.append(f"{label}/{gi}")
                    continue
                seen.setdefault(name, []).append(f"{label}/{gi}")
    missing = sorted(set(trainable.values()) - set(seen))
    duplicate = {n: where for n, where in seen.items() if len(where) != 1}
    if missing or duplicate or unexpected:
        raise RuntimeError(f"[opt-audit] missing={missing[:8]} duplicate={duplicate} "
                           f"unexpected={unexpected[:8]}")
    # 2026-11-30 N16 → R2 修正：只有"可训练的 final_proj 被 lr=0 钉死"才是死锁。
    # A3（--band-heads --head-final-lr 0）是合法冻结：set_band_heads 已把
    # final_proj.requires_grad=False，仅 band 残差头学习，此时不应拦截。
    # 判断依据必须是"组里是否存在 requires_grad 且从零初始化的张量"，不是 lr 数字本身。
    hf_lrs, hf_trainable_zeroinit = [], []
    for optimizer in (opt, opt_gate):
        if optimizer is None:
            continue
        for group in optimizer.param_groups:
            if not group.get("head_final_group"):
                continue
            hf_lrs.append(float(group.get("lr", 0.0)))
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                if float(p.detach().float().abs().max()) == 0.0:
                    hf_trainable_zeroinit.append(p)
    if (hf_trainable_zeroinit and any(lr <= 0 for lr in hf_lrs)
            and not confirm_frozen_head_final):
        raise RuntimeError(
            f"[opt-audit] head_final 组 lr<=0（{hf_lrs}）但组内有 "
            f"{len(hf_trainable_zeroinit)} 个可训练且零初始化的张量（如 final_proj/"
            f"pre_proj_scale），它们会被永久钉死。请用 --head-final-lr>0，"
            f"或用 --confirm-frozen-head-final 显式确认冻结意图。"
            f"注：A3 的 --band-heads 已冻结 final_proj，不触发本校验。")
    return {"trainable_tensors": len(trainable), "covered_once": len(seen),
            "main_groups": len(opt.param_groups),
            "gate_groups": 0 if opt_gate is None else len(opt_gate.param_groups),
            "head_final_lr": hf_lrs[0] if hf_lrs else None}


OOM_EXIT = 42
CYCLE_EXIT = 43
NAN_HALT_EXIT = 44       # 首次非有限即停机（配合外层守护回滚到最近干净 ckpt）
TOTAL_STEPS = 16000
STAGE_ENDS = {4000, 7000, 14000, 15000, 16000}
SWAP_STEP = 4000
MIN_FREE_GB_DIT = 9.0       # 4.05B bf16 ≈ 8.1GB + 余量；低于此不重载
MIN_FREE_GB_TEACHER = 16.0  # 9.4GB 教师 + 6.3GB UMT5-int8 + 激活余量；低于此不加载
StepSpec = namedtuple("StepSpec", "step stage mode ds lr")

_save_threads = []


def sinusoidal_timestep_embedding(t, dim, max_period=10000.0, t_scale=1000.0):
    """由真实噪声强度 t 生成正弦时间步嵌入 [B,dim]（阶段1修复核心）。

    t_scale=1000（2026-11-23 实测修复）：Wan2.2 教师走 ComfyUI 的
    `ModelSamplingDiscreteFlow.timestep(sigma)=sigma*1000`，
    `sinusoidal_embedding_1d` 直接吃这个 0~1000 的值。学生原先喂 t∈[0,1]，
    实测教师 time_embedding.0 输出的 cos(t=0.1,t=0.9)=0.9997（几乎不可分），
    换成 0~1000 后 cos=0.153 —— 即原先是把时间条件喂成了常数。
    """
    half = dim // 2
    dev = t.device
    freqs = torch.exp(-math.log(max_period) *
                      torch.arange(half, device=dev, dtype=torch.float32) / half)
    ang = (t.float() * t_scale)[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _cosine(a, b, x):
    x = min(1.0, max(0.0, x))
    return b + 0.5 * (a - b) * (1.0 + math.cos(math.pi * x))


def _linear(a, b, x):
    x = min(1.0, max(0.0, x))
    return a + (b - a) * x


class UpdateWatch:
    """判断「权重到底动没动」的硬指标（2026-11-23 新增）。

    200 步短测实测：596 个张量里 494 个相对变化 <1e-4（中位数精确为 0），
    `patchify.weight` 150 步累计位移只有 0.67 个 bf16 量子 —— 训练实际空转。
    这里固定跟踪两个张量，把位移换算成「bf16 量子」记进日志，作为每次短测的验收列。
    """
    NAMES = ("patchify.weight", "head.head.weight",
             "full_head.final_proj.weight", "full_head.pre_proj_scale",
             "full_head.alpha", "full_head.out_gain")

    def __init__(self, model):
        self.ref = {}
        params = dict(model.named_parameters())
        # 2026-11-30 N16：full_head 存在时 legacy head 恒冻结、永不更新，
        # 留着这行只会稀释 final_proj=0 的死锁信号。
        skip_legacy = getattr(model, "full_head", None) is not None
        for name in self.NAMES:
            if skip_legacy and name == "head.head.weight":
                continue
            p = params.get(name)
            if p is not None:
                self.ref[name] = p.detach().flatten()[: 1 << 20].clone()

    def report(self, model):
        params = dict(model.named_parameters())
        parts = []
        for name, ref in self.ref.items():
            p = params.get(name)
            if p is None:
                continue
            cur = p.detach().flatten()[: ref.numel()].float()
            rms = float(ref.float().pow(2).mean().sqrt())
            cur_abs = float(cur.abs().mean())
            # 2026-11-26 修正：bf16 是 1+7 尾数，量子 = 2^(floor(log2|w|)-7)；
            # 旧写法 max(rms,|cur|mean)*2^-8 把量子估小了约 1/3（0.0412 处真实量子
            # 2^-12=2.44e-4，旧公式给 1.6e-4），于是"每步几个量子"被高报 ~1.5 倍。
            # 用张量量级（rms）处的量子做标尺：逐元素求 q 会被大量小权重拉低。
            _lvl = max(rms, 1e-12)
            quantum = float(2.0 ** (math.floor(math.log2(_lvl)) - 7))
            dmax = float((cur - ref.float()).abs().max())
            label = name.split('.')[0]
            if name.startswith("full_head."):
                leaf = name.split('.')[-1]
                if leaf in ("alpha", "out_gain", "pre_proj_scale"):
                    label = leaf
                elif leaf == "weight" and ".final_proj." in name:
                    label = "final_proj.w"
                else:
                    label = "full_head.other"
            parts.append(f"{label}={dmax:.2e}({dmax / quantum:.1f}q)")
        return " ".join(parts)


def latent_dataset_stats(files, n=40, seed=0):
    """读前 n 条 latent 报统计量。零预测基线 = sigma_noise^2 + E[x0^2]，noise 标准正态时
    = 1 + E[x0^2]；不归一化到方差 1（那会把零预测推到 2.0，反而更差）。"""
    import random as _random
    pick = files if len(files) <= n else _random.Random(seed).sample(files, n)
    e2 = m = s = 0.0
    cnt = 0
    for f in pick:
        rec = torch.load(f, map_location="cpu", weights_only=False)
        x = rec.get("latent") if isinstance(rec, dict) else rec
        if x is None:
            continue
        x = x.float()
        e2 += float(x.pow(2).mean()); m += float(x.mean()); s += float(x.std())
        cnt += 1
    if not cnt:
        return None
    e2, m, s = e2 / cnt, m / cnt, s / cnt
    return dict(n=cnt, mean=m, std=s, e2=e2, zero=1.0 + e2)


def build_schedule(until_step=TOTAL_STEPS, p1_until=4000, p2_until=7000):
    """按全局步号生成逐步规格。构建纯 CPU，不碰 GPU。
    p1_until: 把 P1 自监督从 4000 延长到该步（用于 3600→4200 的时序混训实验）。
    p2_until: 把 P2 纯蒸馏窗口从 7000 延长到该步（2026-11-26 新增，用于 6808 起继续纯教师蒸馏，
              避免越过 7001 自动切到 P3 自监督/需 ds3 而中断）。"""
    p1_until = int(p1_until)
    # 测试用：SAKIKO_SCHED_TEST_MIN=1 时允许 p1_until=1，便于 2 步内验证 P2 蒸馏
    # 数据链路（ds2 的 v_teacher 读取）。默认 4000 下限，线上行为完全不变。
    _p1_floor = int(os.environ.get("SAKIKO_SCHED_TEST_MIN", "0") or 0)
    if p1_until > 0:
        p1_until = max((_p1_floor if _p1_floor > 0 else 4000), p1_until)
    p2_until = max(p1_until + 1, int(p2_until))
    sch = []
    # P1: 1..p1_until，前 400 步线性 warmup 到 2e-4，随后 cosine 到 1.5e-4（4000 后保持）
    for s in range(1, p1_until + 1):
        if s <= 400:
            lr = 2e-4 * s / 400
        elif s <= 4000:
            lr = _cosine(2e-4, 1.5e-4, (s - 400) / 3600.0)
        else:
            lr = 1.5e-4
        sch.append(StepSpec(s, "P1-self", "self", "ds1", lr))
    # P2: p1_until+1..p2_until，纯离线蒸馏
    for s in range(p1_until + 1, p2_until + 1):
        denom = max(1.0, float(p2_until - (p1_until + 1)))
        sch.append(StepSpec(s, "P2-distill", "distill", "ds2",
                            _cosine(1.5e-4, 1.2e-4, (s - (p1_until + 1)) / denom)))
    # P3: p2_until+1..14000，28 轮 x (200 自监督 + 50 蒸馏回炉)
    for cyc in range(28):
        base = p2_until + 1 + cyc * 250
        self_lr = _linear(1.2e-4, 1.0e-4, cyc / 27.0)
        distill_lr = _linear(4e-5, 3.5e-5, cyc / 27.0)
        for k in range(200):
            sch.append(StepSpec(base + k, "P3-interleave-self", "self", "ds3", self_lr))
        for k in range(200, 250):
            sch.append(StepSpec(base + k, "P3-interleave-distill", "distill", "ds2", distill_lr))
    # P4: 14001..15000，通用高质量收尾
    for s in range(14001, 15001):
        sch.append(StepSpec(s, "P4-polish", "self", "ds3", _linear(6e-5, 4e-5, (s - 14001) / 999.0)))
    # P5: 15001..16000，二次元专项微调（最低 lr + 更大正则）
    for s in range(15001, 16001):
        sch.append(StepSpec(s, "P5-anime", "self", "ds4", _linear(2e-5, 1e-5, (s - 15001) / 999.0)))
    return [x for x in sch if x.step <= until_step]


class ResidentStepStream:
    """进程内常驻的 step 迭代源。

    非 resident：等价于 range(start, until+1)，跑完 StopIteration → 进程正常退出。
    resident：跑到 until 后**驻留**（不退出、不释放模型），轮询控制文件：
      - {"target_step": 2400}   把目标抬到绝对步号 2400
      - {"add_steps": 50}       在当前目标上追加 50 步（读后自动清零，避免重复累加）
      - {"stop": true}          正常收尾退出
    收到更高目标后原地继续产出 step，并同步回写 args.until_step，让循环体内
    依赖 until_step 的判断（终点补存/日志/换装）全部指向新终点。
    """
    def __init__(self, start_step, until_step, cap_step, ctl_path, poll_sec, enabled, args):
        self.next_step = int(start_step)
        self.until = int(until_step)
        self.cap = int(cap_step)
        self.ctl = str(ctl_path)
        self.poll = max(1.0, float(poll_sec))
        self.enabled = bool(enabled)
        self.args = args
        self._idle_logged = False

    def _read_target(self):
        """返回 (new_target|None, stop)。控制文件缺失/损坏时视为无指令。"""
        try:
            with open(self.ctl, "r", encoding="utf-8") as f:
                d = json.load(f)
        except FileNotFoundError:
            return None, False
        except Exception as e:
            print(f"[resident][warn] 读控制文件失败 "
                  f"({type(e).__name__}): {str(e)[:120]}", flush=True)
            return None, False
        stop = bool(d.get("stop", False))
        new_t = None
        raw_t = d.get("target_step")
        if raw_t is not None:
            try:
                new_t = int(raw_t)
            except (TypeError, ValueError):
                pass
        raw_add = d.get("add_steps", 0)
        if raw_add:
            try:
                a = int(raw_add)
                if a:
                    new_t = max(new_t or 0, self.until + a)
                    d["add_steps"] = 0  # 消费掉，避免下轮重复累加
                    try:
                        with open(self.ctl, "w", encoding="utf-8") as f:
                            json.dump(d, f, ensure_ascii=False, indent=2)
                    except Exception:
                        pass
            except (TypeError, ValueError):
                pass
        if new_t is not None and new_t <= self.until:
            new_t = None
        return new_t, stop

    def __iter__(self):
        return self

    def __next__(self):
        if self.next_step <= self.until:
            s = self.next_step
            self.next_step += 1
            return s
        if not self.enabled:
            raise StopIteration
        # 到点驻留：轮询控制文件，直到拿到更高目标或 stop
        while self.next_step > self.until:
            new_t, stop = self._read_target()
            if stop:
                print("[resident] 收到 stop=true，正常收尾退出", flush=True)
                raise StopIteration
            if new_t is not None:
                new_t = min(new_t, self.cap)
                if new_t > self.until:
                    print(f"[resident] 目标提升 step{self.until} → step{new_t}，"
                          f"原地继续（模型不重载，零冷启动）", flush=True)
                    self.until = new_t
                    self.args.until_step = new_t
                    break
            if not self._idle_logged:
                print(f"[resident] step{self.until} 已到目标，常驻驻留中；"
                      f"等待控制文件 {self.ctl} 的新目标（轮询 {self.poll}s）。"
                      f"发指令：target_step 或 add_steps；停止：stop=true", flush=True)
                self._idle_logged = True
            time.sleep(self.poll)
        s = self.next_step
        self.next_step += 1
        return s


def parse_sigma_band_quota(spec):
    """Parse '0-0.3:0.15,0.3-0.8:0.45,0.8-1:0.40' into [(lo,hi,w)]."""
    if not str(spec or "").strip():
        return None
    bands = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"sigma band missing ':': {part!r}")
        rng, wtxt = part.rsplit(":", 1)
        if "-" not in rng:
            raise ValueError(f"sigma band range missing '-': {rng!r}")
        lo_s, hi_s = rng.split("-", 1)
        lo, hi, w = float(lo_s), float(hi_s), float(wtxt)
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(f"sigma band invalid: {part!r}")
        if w < 0.0:
            raise ValueError(f"sigma band weight <0: {part!r}")
        bands.append((lo, hi, w))
    total = sum(w for _, _, w in bands)
    if not bands or abs(total - 1.0) > 1e-6:
        raise ValueError(f"sigma band weights must sum to 1.0, got {total}: {spec!r}")
    return bands


def parse_lagrange_set(spec):
    valid = {"patch", "hf", "fdiff"}
    vals = [s.strip() for s in str(spec or "").split(",") if s.strip()]
    bad = sorted(set(vals) - valid)
    if bad:
        raise ValueError(f"unknown lagrange constraints: {bad}; valid={sorted(valid)}")
    return set(vals)


def lagrange_coef(lam, metric, target, kp=0.1, lam_max=2.0):
    """PI coefficient: P reacts to current violation, I state is updated after opt."""
    err = max(0.0, float(target) - float(metric.detach()))
    return min(float(lam_max), max(0.0, float(lam) + float(kp) * err))


def lagrange_step(lam, err, lr=0.02, max_growth=0.60, bootstrap=0.01,
                  lam_max=2.0):
    """Integral update with a relative growth cap.

    ``max_growth=0.6`` means the next λ may be at most 1.6× the previous one.
    A pure relative cap would lock λ=0 forever (0×1.6=0), so ``bootstrap``
    allows a small absolute first increment. Set ``max_growth<0`` to disable
    the cap; ``lam_max`` remains the hard ceiling.
    """
    prev = max(0.0, float(lam))
    cand = prev + max(0.0, float(lr)) * max(0.0, float(err))
    if float(max_growth) < 0.0:
        return min(float(lam_max), max(0.0, cand))
    cap = prev + max(prev * float(max_growth), max(0.0, float(bootstrap)))
    return min(float(lam_max), max(0.0, min(cand, cap)))


def lagrange_spike_skip(cur_loss, prev_loss, ratio=1.5, min_loss=0.0):
    """Skip a lambda update when the current loss spikes.

    ``prev_loss is None`` means the first lambda update: never skip.
    Non-finite current loss always skips. ``ratio<=0`` disables the check
    except for non-finite loss.
    """
    try:
        cur = float(cur_loss)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(cur):
        return True
    if prev_loss is None or float(ratio) <= 0.0:
        return False
    return bool(cur > float(min_loss)
                and cur > float(prev_loss) * float(ratio))


def print_schedule(sch, args):
    print("[dry-run] 阶段总览（纯 CPU，未初始化 CUDA）")
    groups = []
    for spec in sch:
        stage = spec.stage
        if stage.startswith("P3-interleave-"):
            stage = "P3-" + stage.rsplit("-", 1)[1]  # 28 轮合并显示
        if not groups or groups[-1][0] != stage:
            groups.append([stage, spec.step, spec.step, spec.mode, spec.ds, spec.lr, spec.lr])
        else:
            g = groups[-1]
            g[2] = spec.step
            g[5] = min(g[5], spec.lr)
            g[6] = max(g[6], spec.lr)
    for stage, a, b, mode, ds, lo, hi in groups:
        print(f"  {stage:26s} step {a:5d}..{b:5d}  mode={mode:8s} ds={ds:3s} lr {lo:.2e}..{hi:.2e}")
    print(f"  共 {len(sch)} 步，终点 step {sch[-1].step if sch else 0}")
    for key, path in (("ds1", args.ds1), ("ds2", args.ds2), ("ds3", args.ds3), ("ds4", args.ds4)):
        used = any(x.ds == key for x in sch)
        n = len(list_pt(path)) if path else 0
        flag = "需准备" if used and n == 0 else ("OK" if n else "未使用")
        print(f"  {key}: {path or '(未指定)'}  文件数={n}  [{flag}]")


def validate_data(sch, args):
    """涉及到的阶段数据集必须存在且非空；不静默退化。"""
    cache = {}
    for key in ("ds1", "ds2", "ds3", "ds4"):
        path = getattr(args, key)
        if any(x.ds == key for x in sch):
            _startup_trace(f"validate {key} begin path={path}")
            if not path:
                raise SystemExit(f"[data] 阶段需要 {key}，但 --{key} 未指定")
            files = list_pt(path)
            _startup_trace(f"validate {key} list_pt {len(files)}")
            if not files:
                if key == "ds2" and getattr(args, "p2_autogen", False):
                    cache[key] = []
                    print(f"[data] ds2 暂空：--p2-autogen 会在 step{SWAP_STEP} 现场生成缓存", flush=True)
                    continue
                raise SystemExit(f"[data] 阶段需要 {key}，但目录为空或无 .pt: {path}")
            if key == "ds2" and getattr(args, "data_gate_report", ""):
                files = apply_data_gate(
                    files, args.data_gate_report,
                    strict=bool(getattr(args, "data_gate_strict", False)),
                    seed=getattr(args, "shuffle_seed", 0),
                )
            cache[key] = files
            print(f"[data] {key}={len(files)} 条  {path}", flush=True)
            if key == "ds1":
                base = list_pt(args.ds1)
                extra = list_pt(args.ds1_extra) if args.ds1_extra else []
                _startup_trace(f"validate ds1 base={len(base)} extra={len(extra)}")
                # 用户定稿：ds1:extra 按 --extra-ratio 确定性混采（例如 9f:13f=1:3）
                # source 模式按源视频配平：700 个 9f/13f 重叠源不再双喂，
                # 1283 个 13f 独有源不再相对饿死。
                a_per, b_per = _parse_ratio(args.extra_ratio)
                if extra and getattr(args, "sample_balance", "ratio") == "source":
                    files = SourceBalancedFiles(
                        base, extra,
                        nine_slots=getattr(args, "source_nine_slots", 3),
                        total_slots=4,
                        shuffle_seed=args.shuffle_seed,
                    )
                    print(f"[data] ds1 source-balanced: 9f源={len(files.nine)} "
                          f"13f源={len(files.thirteen)} "
                          f"9f槽={getattr(args,'source_nine_slots',3)}/4", flush=True)
                _ds1_report = getattr(args, "data_gate_report_ds1", "") or ""
                if _ds1_report:
                    # 2026-11-26 修复：门禁此前只挂 ds2，ds1 裸走 MixedFiles 混池。
                    # 接 ds1 专用分组报告（与 ds2 同构；--pair-cache 继承 σ/场景）。
                    # 注意：ds1 无 v_teacher，分组只做质量+场景(σ参考)过滤轮转；
                    # 与 sample_balance=source 互斥，同时给时 gate 优先（只过滤 base）。
                    files = apply_data_gate(
                        base, _ds1_report,
                        strict=bool(getattr(args, "data_gate_strict", False)),
                        seed=getattr(args, "shuffle_seed", 0))
                    print(f"[data] ds1 gate <- {_ds1_report} kept={len(files)}", flush=True)
                else:
                    files = MixedFiles(base, extra, a_per, b_per) if extra else base
                _startup_trace(f"validate ds1 sampler len={len(files)}")
                if args.holdout > 0:
                    files, hold = _split_holdout(files, args.holdout)
                    cache["holdout"] = hold
                    print(f"[data] ds1 holdout={len(hold)} 条（按源视频哈希，ratio={args.holdout}）", flush=True)
                if args.shuffle_seed:
                    files = ShuffledFiles(files, args.shuffle_seed)
                    print(f"[data] ds1 shuffle seed={args.shuffle_seed}", flush=True)
                cache[key] = files
                uniq = len(base) + len(extra)
                sched_name = ("SourceBalancedFiles（每源4槽）"
                              if getattr(args, "sample_balance", "ratio") == "source"
                              else "MixedFiles 周期展开")
                print(f"[data] ds1 unique={uniq} 条（9f={len(base)} + extra={len(extra)}）；"
                      f"schedule_len={len(files)}（{sched_name}，不是唯一池子）", flush=True)
    return cache


_TRAIN_STATE = {}
_TRAIN_CONFIG = {}
# 2026-12-08 DPL 旁挂 Shadow：模块级引用，save_ckpt 写独立 sidecar 用；
# 不进主 ckpt payload、不影响主干结构。main 初始化时赋值。
_DPL_SHADOW = None
# 2026-12-09 SXPL 语义条件快照：每步主前向后赋值，供 shadow 的 cond 通路使用。
_main_cond_snapshot = None
# 2026-11-25：夜间节点续训暴露出 ckpt 只存权重、不存 Adafactor/AdamW 状态，
# 每次 resume 动量全部清零。这里在写盘时同步抓取 CPU 快照。
_SAVE_OPTIM = {}
# 2026-11-27：EMA 权重（CPU bf16，避免 GPU 20GB 被 6.2GB EMA 挤爆）。
_EMA_STATE = {"params": None, "last_step": 0}
# 2026-12-09 NSPH-V：按 σ 桶维护的 target v* 二阶矩 EMA（尺度层用）。
# 只来自 target（真实 v*），绝不来自预测误差 —— 防"尺度追逐模型误差"。
# 与训练 ckpt 一起存档，保证 resume 后尺度统计连续。
_NSPH_SCALE_STATE = {"m2": None, "bins": 8, "decay": 0.99}


# 2026-12-09：OOM 显存取证（用户提供的排查代码）。ROCm native allocator
# 碎片累积导致 20+ 步后 OOM，需要 inactive_split_bytes / num_alloc_retries
# 这类硬证据定位，不再盲试配置。默认在 OOM 时自动打一份，可关。
_MIB = 1024 ** 2


def memory_report(tag=""):
    try:
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        free, total = torch.cuda.mem_get_info()
        stats = torch.cuda.memory_stats()
        keys = ("inactive_split_bytes.all.current", "inactive_split_bytes.all.peak",
                "num_alloc_retries", "num_ooms", "active_bytes.all.current",
                "requested_bytes.all.current")
        print(f"\n===== GPU MEMORY [{tag}] =====", flush=True)
        print(f"device free:        {free/_MIB:.1f} MiB", flush=True)
        print(f"device total:       {total/_MIB:.1f} MiB", flush=True)
        print(f"allocated:          {allocated/_MIB:.1f} MiB", flush=True)
        print(f"reserved:           {reserved/_MIB:.1f} MiB", flush=True)
        print(f"reserved-allocated: {(reserved-allocated)/_MIB:.1f} MiB", flush=True)
        for k in keys:
            if k in stats:
                v = stats[k]
                v = f"{v/_MIB:.1f} MiB" if "bytes" in k else v
                print(f"{k}: {v}", flush=True)
        print(torch.cuda.memory_summary(abbreviated=True), flush=True)
    except Exception as e:
        print(f"[mem-report][warn] {e}", flush=True)


def save_memory_snapshot(out_dir, step):
    try:
        snap = torch.cuda.memory_snapshot()
        p = os.path.join(out_dir, f"oom_snapshot_step{step}.json")
        with open(p, "w") as f:
            json.dump(snap, f, default=str)
        print(f"[mem-snapshot] saved {p}", flush=True)
    except Exception as e:
        print(f"[mem-snapshot][warn] {e}", flush=True)


def _ema_init(model, decay):
    import torch as _t
    # 2026-11-30 N14：EMA 只对可训练参数建快照。冻结的 legacy head 等
    # 139.93M 参数永不更新，快照它们纯属 CPU/PCIe 浪费。
    params = {n: p.detach().to("cpu", copy=True).to(_t.bfloat16)
              for n, p in model.named_parameters() if p.requires_grad}
    _EMA_STATE["params"] = params
    _EMA_STATE["last_step"] = 0
    _EMA_STATE["decay"] = float(decay)
    n = sum(v.numel() for v in params.values())
    print(f"[ema] init cpu-bf16 params={len(params)} tensors={n/1e9:.3f}B "
          f"decay={decay} (trainable-only, N14)", flush=True)


def _ema_update(model, step, decay, every):
    import torch as _t
    if _EMA_STATE["params"] is None:
        return
    last = int(_EMA_STATE["last_step"])
    if step - last < every:
        return
    k = step - last
    d = float(decay) ** k
    # ★ 2026-12-10 ROCm/WSL：EMA 每 N 步遍历 2589 个参数逐个 to("cpu")，
    # 高频 PCIe 同步让 HIP 异步队列堆到临界，后续 dpl.py 的 .item() 同步点
    # 触发 HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION + GPU hang（step30 实测，
    # 峰值仅 15.89GB 并非 OOM）。显式屏障保证队列清空后再做大批量传输。
    # 只加同步、不改 EMA 数学（d=decay^k 已补偿间隔）。回滚 PYRAGATE_EMA_BARRIER=0。
    if str(os.environ.get("PYRAGATE_EMA_BARRIER", "1")).strip().lower() \
            not in ("0", "false", "no", "off"):
        try:
            _t.cuda.synchronize()
        except Exception:
            pass
    with _t.no_grad():
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue   # N14：冻结参数不进 EMA
            e = _EMA_STATE["params"].get(n)
            if e is None:
                # v3.2 resume 时新模块（text_cross/sigma_adapter/context/repa）
                # 在旧 ckpt 的 ema_state 里没有 key。旧逻辑 continue 会让它们
                # 永远不进 EMA；这里用当前权重补种，下一步起正常滑动。
                _EMA_STATE["params"][n] = p.detach().to("cpu", copy=True).to(_t.bfloat16)
                continue
            e.mul_(d).add_(p.detach().to("cpu").to(_t.bfloat16), alpha=1.0 - d)
    _EMA_STATE["last_step"] = step



_REPA_WARNED = set()
_AUX_WARNED = set()


def _repa_target_path(repa_dir, fpath):
    """按与 text_tokens 相同的 basename 约定拼 REPA 教师特征缓存路径。"""
    if not repa_dir or not fpath:
        return None
    return os.path.join(str(repa_dir), os.path.basename(str(fpath)))


def _load_repa_target(path, device, dim):
    """读离线 DINOv2 教师特征缓存，返回 [F,P,D] fp32 张量（无梯度，调用侧再 detach）。

    缓存契约（沿用 model/<cache>/<6位序号>.pt 约定）：dict 含 ``feature`` 张量，
    形状 [F,P,D] / [B,F,P,D] / [P,D]；D 必须等于 repa_proj 输出维。教师侧不进反传。
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    feat = obj["feature"] if isinstance(obj, dict) and "feature" in obj else obj
    if not torch.is_tensor(feat):
        raise TypeError(f"repa cache {path}: feature 非张量 {type(feat)}")
    feat = feat.to(torch.float32)
    if feat.ndim == 2:
        feat = feat.unsqueeze(0)
    if feat.ndim == 4:  # [B,F,P,D] -> 取第 0 样本（distill B=1 路径）
        feat = feat[0]
    if feat.ndim != 3:
        raise ValueError(f"repa cache {path}: feature 维数 {feat.ndim} != 3")
    if int(feat.shape[-1]) != int(dim):
        raise ValueError(
            f"repa cache {path}: dim {int(feat.shape[-1])} != repa_dim {int(dim)}")
    return feat.to(device=device)


def _compute_isara_loss(model, args, step, x0, text_emb, fpath, device,
                        sigma=None, proxy_cache=None):
    """iREPA + SARA-lite TRD。

    - iREPA 官方口径：Conv2d 投影在学生 tap 上，教师 DINOv2 特征做空间 z-score。
    - SARA-lite：文本显著性只在冻结的路由侧算（与官方 Stage2 冻结 aligner 对齐），
      路由权重来自未归一化特征；TRD loss 用 iREPA 空间归一化后的特征。
    - 非官方 SARA 复现：缺 V-JEPA/SAM3.1/Qwen3-VL Stage1 资产，日志标注 SARA-LITE。
    """
    tap = getattr(model, "_last_repa_feature", None)
    if tap is None or getattr(model, "isara_proj", None) is None:
        raise RuntimeError("[isara][fatal] _last_repa_feature/isara_proj 缺失")
    from isara.dataset_repa import target_path as _ds_target_path
    from isara.dataset_repa import load_target as _ds_load_target
    from isara.irepa_proj import align_tokens as _irepa_align
    from isara.sara_router import or_pair_weights as _sara_or
    from isara.combined_loss import trd_loss as _trd_loss

    path = _ds_target_path(args.repa_cache_dir, fpath)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(path or "<empty repa_cache_dir>")
    D = int(model.isara_proj.out_channels)
    tea = _ds_load_target(path, device, D)          # [F,P,D]，F>=1 帧

    pt, ph, pw = model.cfg.patch_size
    T0, H0, W0 = (int(x0.shape[2]), int(x0.shape[3]), int(x0.shape[4]))
    Hg, Wg = H0 // int(ph), W0 // int(pw)
    stu_conv, _ = model.isara_conv_project(tap, (T0, Hg, Wg))  # [B,N,D]
    # 主对齐只用第 0 帧，保持与原行为逐位一致（原来 align_tokens 内部也会
    # 因 tea.shape[0]!=B 取 tea[0:1]，这里显式化，避免 F 帧语义被误当 batch）。
    tea_main = tea[0:1] if tea.ndim == 3 else tea
    stu_raw, tea_raw = _irepa_align(stu_conv, tea_main, x0, model.cfg.patch_size)

    # 路由：未归一化特征 + pooled 文本，aligner 只更新自身参数，不回传学生主干。
    w = model.sara_saliency(stu_raw.detach(), tea_raw.detach(), text_emb)
    W = _sara_or(w)

    # loss：iREPA 空间归一化后的特征空间，token-relation distillation。
    s = model.isara_spatial_zscore(stu_raw)
    t = model.isara_spatial_zscore(tea_raw).detach()
    trd = _trd_loss(s, t, W)

    # CREPA 跨帧项：学生 t 帧 vs 教师 t±d 帧。教师已 detach，梯度局部化。
    crepa = None
    if tea.ndim == 3 and tea.shape[0] > 1:
        try:
            from isara.crepa_proxy import crepa_trd as _crepa_trd, crepa_weight as _cw
            _cw_val = _cw()
            if _cw_val > 0:
                crepa = _crepa_trd(s, tea, x0, model.cfg.patch_size,
                                   T0, W, d=None)
                if crepa is not None and not globals().get("_CREPA_HIT_LOGGED"):
                    globals()["_CREPA_HIT_LOGGED"] = True
                    print(f"[crepa][hit] weight={_cw_val} teacher_frames="
                          f"{tea.shape[0]} value={float(crepa.detach()):.6f}",
                          flush=True)
        except (ImportError, ValueError) as _e:
            if not globals().get("_CREPA_WARNED"):
                globals()["_CREPA_WARNED"] = True
                print(f"[crepa][warn] {type(_e).__name__}: {str(_e)[:120]}",
                      flush=True)

    _warm = max(0, int(args.repa_warmup))
    scale = (float(step) / _warm) if (step < _warm and _warm > 0) else 1.0
    # GPA：对齐路径可调度（forward / generative / both）。
    # generative 路径把对齐信号集中在去噪后期（sigma 低、生成性强）；
    # 代理特征 detach 缓存，梯度只走当前学生步。
    _fw, _gw = 1.0, 0.0
    if os.environ.get("ISARA_ALIGN_PATH", "forward").strip().lower() != "forward":
        try:
            from isara.gpa_policy import path_weights as _pw
            _fw, _gw = _pw(sigma)
            if _gw > 0:
                global _GPA_PROXY_CACHE
                try:
                    _GPA_PROXY_CACHE
                except NameError:
                    from isara.gpa_policy import ProxyCache as _ProxyCache
                    _GPA_PROXY_CACHE = _ProxyCache()
                _GPA_PROXY_CACHE.put(stu_raw, sigma)
        except (ImportError, ValueError) as _e:
            if not globals().get("_GPA_WARNED"):
                globals()["_GPA_WARNED"] = True
                print(f"[gpa][warn] {type(_e).__name__}: {str(_e)[:120]}",
                      flush=True)

    # 路径权重直接调制对齐强度：生成性越强 → 对齐信号越强。
    # forward=1.0；generative=strength(0~1)；both=1+mix*strength(1~1.5)。
    # 这是刻意设计：both 模式叠加而非重新分配，放大幅度由 ISARA_PROXY_MIX 控制。
    loss_i = (float(args.repa_weight)
              * float(args.isara_trd_weight) * _GUARD["trd_scale"] * scale
              * trd * (_fw + _gw))
    _crepa_term = 0.0
    if crepa is not None:
        _cw_val = (os.environ.get("ISARA_CREPA_WEIGHT", "0") or "0")
        _crepa_term = (float(_cw_val) * float(args.repa_weight)
                       * _GUARD["trd_scale"] * scale * float(crepa.detach()))
        # 与 TRD 路径同口径：共享 trd_scale 守卫与 warmup scale；统计值 _crepa_term
        # 用的就是这套系数，loss 增量原先漏乘两者，导致日志口径与回传梯度不等价。
        loss_i = loss_i + (float(_cw_val) * float(args.repa_weight)
                           * _GUARD["trd_scale"] * scale * crepa)
    stats = {
        "trd": float(trd.detach()),
        "crepa": _crepa_term,
        "align_fwd": _fw,
        "align_gen": _gw,
        "route": float(w.detach().mean()),
        "scale": scale,
    }
    return loss_i, stats


_PSD_EDGES = (0.0, 0.08, 0.16, 0.24, 0.32, 0.64, 1.0, 1.5)
_PSD_CACHE = {}


def _psd_masks(h, w, device, backend=None):
    backend = (backend or _SPECTRUM_BACKEND).lower()
    wf = w if backend != 'fft' else w // 2 + 1
    key = (h, wf, str(device), backend)
    if key in _PSD_CACHE:
        return _PSD_CACHE[key]
    if backend != 'fft':
        fy = torch.arange(h, device=device, dtype=torch.float32) / max(h, 1) * 2.0
        fx = torch.arange(wf, device=device, dtype=torch.float32) / max(wf, 1) * 2.0
    else:
        fy = torch.fft.fftfreq(h, d=1.0, device=device).abs() * 2.0
        fx = torch.fft.rfftfreq(w, d=1.0, device=device).abs() * 2.0
    r = torch.sqrt(fy[:, None].pow(2) + fx[None, :].pow(2))
    masks = []
    for lo, hi in zip(_PSD_EDGES[:-1], _PSD_EDGES[1:]):
        masks.append((r >= lo) & (r < hi))
    _PSD_CACHE[key] = masks
    return masks


def radial_psd_loss(pred, target, backend=None):
    """按归一化径向频带匹配 pred/target 的功率占比（不含 DC）。

    不做绝对能量匹配，只匹配频谱形状；低频/中频/高频各带同权 MSE。
    pred/target: [B,C,T,H,W]，float32。
    默认 DCT 实数功率谱；backend='fft' 回退旧 rfft2。
    """
    backend = (backend or _SPECTRUM_BACKEND).lower()
    if backend != 'fft':
        from wavelet_loss import dct2
        p = dct2(pred.float()).pow(2)
        t = dct2(target.float().detach()).pow(2)
    else:
        p = torch.fft.rfft2(pred.float(), dim=(-2, -1)).abs().pow(2)
        t = torch.fft.rfft2(target.float().detach(), dim=(-2, -1)).abs().pow(2)
    p = p.mean(dim=(0, 1, 2))
    t = t.mean(dim=(0, 1, 2))
    p[0, 0] = 0.0
    t[0, 0] = 0.0
    masks = _psd_masks(p.shape[0], pred.shape[-1], p.device, backend)
    total_p = p.sum() + 1e-12
    total_t = t.sum() + 1e-12
    fp = torch.stack([p[m].sum() / total_p for m in masks])
    ft = torch.stack([t[m].sum() / total_t for m in masks])
    return torch.nn.functional.mse_loss(fp, ft.detach())


def dct2_matmul(x):
    """2026-11-29 DCT-II 正交变换（纯 torch matmul，GPU 可回传）。

    输入 x: [..., H, W] float；输出同形状 DCT 系数。
    相比 rfft2：纯实数、无复数 backward，ROCm 上更快更稳。
    矩阵按 (device,dtype,N) 缓存，避免每步重建。
    注意：本模块 torch 为 lazy import，签名不能用 torch.Tensor 注解。
    """
    H, W = x.shape[-2], x.shape[-1]
    dev, dt = x.device, x.dtype
    def _basis(n):
        key = (str(dev), str(dt), n)
        b = _DCT_BASIS_CACHE.get(key)
        if b is None:
            k = torch.arange(n, device=dev, dtype=torch.float64)
            j = torch.arange(n, device=dev, dtype=torch.float64)
            # DCT-II 正交基: B[k,j] = sqrt(2/n)*cos(pi*k*(2j+1)/(2n)), k=0 行用 sqrt(1/n)
            B = torch.cos((math.pi / n) * k[:, None] * (j[None, :] + 0.5))
            B[0] = 1.0 / math.sqrt(2.0)
            B = (B * math.sqrt(2.0 / n)).to(dt)
            _DCT_BASIS_CACHE[key] = B
            b = B
        return b
    BH, BW = _basis(H), _basis(W)
    # y = BH @ x @ BW^T，最后两维 matmul
    return torch.matmul(torch.matmul(BH, x), BW.transpose(-2, -1))


_DCT_BASIS_CACHE = {}


def _lwt_ll(x, levels):
    """2026-11-29: LWT 最深 LL 子带，作为正交 1/2^levels 降采样。

    无参数、无 state_dict，可热启动。x: [..., H, W]。
    """
    from wavelet_loss import lwt2
    c = lwt2(x, levels)
    for _ in range(int(levels)):
        c = c[0]
    return c


def wpt_antigrid_loss(lum, levels=2):
    """2026-11-29: WPT 版反网格——惩罚非最低频子带能量占比，返回标量。

    lum: [B,H,W] 已 mean 掉 C/T 的亮度近似。无参数、可热启动。
    """
    from wavelet_loss import wpt_grid_loss
    return wpt_grid_loss(lum, levels=levels).mean()


def spectrum_shape_loss(pred, target, high_lo: float = 0.25,
                        high_hi: float = 0.5, slope_weight: float = 0.5,
                        backend=None):
    """匹配 0.25-0.5 高频能量占比 + 径向 log-log 斜率。

    pred/target: [B,C,T,H,W] float32。只匹配形状，不做绝对幅值压制。
    默认 DCT 实数功率谱；backend='fft' 回退旧 rfft2。
    """
    backend = (backend or _SPECTRUM_BACKEND).lower()
    if backend != 'fft':
        from wavelet_loss import dct2
        p = dct2(pred.float()).pow(2)
        t = dct2(target.float().detach()).pow(2)
    else:
        p = torch.fft.rfft2(pred.float(), dim=(-2, -1)).abs().pow(2)
        t = torch.fft.rfft2(target.float().detach(), dim=(-2, -1)).abs().pow(2)
    p = p.mean(dim=(0, 1, 2))
    t = t.mean(dim=(0, 1, 2))
    p[0, 0] = 0.0
    t[0, 0] = 0.0
    h, w = pred.shape[-2], pred.shape[-1]
    if backend != 'fft':
        fy = torch.arange(h, device=p.device, dtype=torch.float32) / max(h, 1) * 2.0
        fx = torch.arange(w, device=p.device, dtype=torch.float32) / max(w, 1) * 2.0
    else:
        fy = torch.fft.fftfreq(h, d=1.0, device=p.device).abs() * 2.0
        fx = torch.fft.rfftfreq(w, d=1.0, device=p.device).abs() * 2.0
    r = torch.sqrt(fy[:, None].pow(2) + fx[None, :].pow(2))
    hmask = (r >= high_lo) & (r < high_hi)
    total_p = p.sum() + 1e-12
    total_t = t.sum() + 1e-12
    hp = p[hmask].sum() / total_p
    ht = t[hmask].sum() / total_t
    high_loss = (hp - ht).abs() / (ht.abs() + 1e-3)
    # 8 个等宽径向环的 log-log 斜率，约束整体频谱衰减。
    edges = torch.linspace(0.04, 0.70, 9, device=p.device)
    sp, st = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.any():
            sp.append(p[m].mean())
            st.append(t[m].mean())
    if len(sp) >= 3:
        ep = torch.stack(sp).clamp_min(1e-12).log()
        et = torch.stack(st).clamp_min(1e-12).log()
        x = torch.linspace(-1.0, 1.0, len(sp), device=p.device)
        xm = x - x.mean()
        slope_p = (ep * xm).sum() / (xm.pow(2).sum() + 1e-12)
        slope_t = (et * xm).sum() / (xm.pow(2).sum() + 1e-12)
        slope_loss = (slope_p - slope_t).abs()
    else:
        slope_loss = p.new_zeros(())
    return high_loss + slope_weight * slope_loss


def _optimizer_state_cpu(opt) -> dict:
    """把 optimizer.state_dict() 中的张量同步拷到 CPU，再交给异步写盘线程。"""
    if opt is None:
        return {}
    import torch as _t

    def _cpu(v):
        if _t.is_tensor(v):
            return v.detach().cpu().clone()
        if isinstance(v, dict):
            return {k: _cpu(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(_cpu(x) for x in v)
        return v

    return _cpu(opt.state_dict())


def _scan_nonfinite(obj, prefix="", out=None):
    """递归扫描嵌套结构里的非有限浮点张量（CPU 侧写盘守卫用，纯只读）。

    2026-12-08 step2286 NaN 事故：ckpt 写盘前必须确认 model/optimizer 全有限，
    否则坏权重落盘后采样第 1 步就 x_mean=nan，整段评测白跑。本函数只在 CPU
    张量上跑，不触发 GPU 同步；由 SAKIKO_CKPT_FINITE_GUARD 控制（默认开）。
    """
    if out is None:
        out = []
    if torch.is_tensor(obj):
        if obj.is_floating_point() and obj.numel():
            n = int((~torch.isfinite(obj)).sum().item())
            if n:
                out.append((prefix or "<tensor>", n))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _scan_nonfinite(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _scan_nonfinite(v, f"{prefix}[{i}]", out)
    return out


def _is_name_subsequence(old, new) -> bool:
    """old 是否为 new 的**保序子序列**（纯插入，无删除、无重排）。

    有重名（权重共享）时位置语义不唯一，直接保守拒绝。
    """
    if not old:
        return True
    if len(old) > len(new):
        return False
    if len(set(old)) != len(old) or len(set(new)) != len(new):
        return False
    it = iter(new)
    for x in old:
        for y in it:
            if y == x:
                break
        else:
            return False
    return True


def _remap_optim_state_by_name(opt, saved_st, saved_names, now_names):
    """纯新增参数时按**参数名**重映射优化器状态（保住旧动量，新参数零状态）。

    AdamW/Adafactor 的 ``load_state_dict`` 是按 param_groups 的**位置**映射
    state 的，只要新增参数插在中途，后面所有 state 都会静默错位
    （历史上就是靠"顺序不一致直接 fatal"挡住的）。
    但"纯插入零初始化分支"是安全的：旧参数的 state 语义没变，只需按名搬回去。
    这里返回 ``(new_state_dict, hit, miss)``；判定不安全时返回 ``None``，
    由调用方走原来的 fatal 分支。

    2026-12-02：为 HOM-3 的 HGM/GRN 分支（插入在 FFN 内部）而加。
    """
    if opt is None or not saved_st:
        return None
    flat_saved = [n for g in saved_names for n in g]
    flat_now = [n for g in now_names for n in g]
    # 2026-12-08：除"纯插入"外，再允许"纯删除"（now 是 saved 的保序子集），
    # 例如删除死权重 repa_proj 后续训。此时按名重映射，缺失参数的 state 丢弃，
    # 其余参数动量全部保住；重排/跨组迁移仍返回 None 落到 fatal。
    _pure_insert = (len(saved_names) == len(now_names)
                    and _is_name_subsequence(flat_saved, flat_now))
    _pure_delete = _is_name_subsequence(flat_now, flat_saved)
    if not (_pure_insert or _pure_delete):
        return None
    idx = {n: i for i, n in enumerate(flat_saved)}
    old_state = dict(saved_st.get("state", {}) or {})
    cur = opt.state_dict()
    new_state = {}
    hit = miss = 0
    for i, nm in enumerate(flat_now):
        j = idx.get(nm)
        if j is not None and j in old_state:
            new_state[i] = old_state[j]
            hit += 1
        else:
            miss += 1
    return {"state": new_state,
            "param_groups": cur["param_groups"]}, hit, miss


def _optimizer_param_names(model, optimizer) -> list[list[str]]:
    """把优化器 param_groups 里的参数映射回模型参数名。

    2026-11-25：Adafactor/AdamW 的 load_state_dict 是按 param_groups 的
    参数顺序映射 state 的；任何新增/删除/重排模块都会让 state 静默错位
    （rpe_table 拿到 1D 的 variance 状态，第一次 step 就 assert）。
    这里把名字顺序写进 ckpt，resume 时逐组比对，不一致直接拒绝。
    """
    name_by_id = {id(p): n for n, p in model.named_parameters()}
    return [[name_by_id.get(id(p), "<non-model>") for p in g["params"]]
            for g in optimizer.param_groups]


def save_ckpt(model, step, loss, out_dir, filename):
    """复用 train_backbone 的原子写盘逻辑；串行化 CPU 拷贝，避免内存翻倍。

    2026-11-23：把 sample_cursor / running / best_loss / n_done / zero_running
    一起写进 ckpt，resume 时不再把 avg/best 和样本进度重置。
    """
    # 2026-11-25: --no-ckpt 此前只存在于 argparse、没有任何调用点，实际仍会写
    # 7.4GB 探针。现在在唯一写盘入口统一短路，保证 smoke 真的不落盘。
    if _TRAIN_CONFIG.get("no_ckpt"):
        print(f"[ckpt] --no-ckpt: skip save step{step} {filename}", flush=True)
        return
    for th in _save_threads:
        if th.is_alive():
            th.join()
    _save_threads.clear()
    os.makedirs(out_dir, exist_ok=True)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ema_payload = None
    if _EMA_STATE.get("params") is not None:
        _final_only = bool(_TRAIN_CONFIG.get("ema_save_final_only", True))
        if (not _final_only) or int(step) == int(_TRAIN_CONFIG.get("until_step", -1)):
            ema_payload = {k: v.clone() for k, v in _EMA_STATE["params"].items()}
    # RNG 状态随档保存：resume 后全局 dropout / 文本丢弃 / 数据打乱序列可严格
    # 重播；旧档无该字段时恢复路径自动跳过，退回按 seed 重新播种。
    _rng_payload = {
        "torch": torch.random.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state_all()
                 if torch.cuda.is_available() else None),
        "python": random.getstate(),
    }
    payload = {"model": state_cpu, "step": step, "cfg": str(model.cfg),
               "loss": float(loss), "train_state": dict(_TRAIN_STATE),
               "train_config": dict(_TRAIN_CONFIG),
               "rng_state": _rng_payload,
               "optimizer_state": {k: _optimizer_state_cpu(v)
                                   for k, v in _SAVE_OPTIM.items()},
               "optimizer_param_names": {k: _optimizer_param_names(model, v)
                                         for k, v in _SAVE_OPTIM.items() if v is not None},
               "model_param_names": [n for n, _ in model.named_parameters()],
               "full_head_disable": list(getattr(model.cfg, "full_head_disable", ()) or ())}
    if ema_payload is not None:
        payload["ema_state"] = ema_payload
        payload["ema_step"] = int(_EMA_STATE.get("last_step", 0))
        payload["ema_decay"] = float(_EMA_STATE.get("decay", 0.0))
    # 2026-12-09 NSPH-V 尺度 EMA：随 ckpt 存档，resume 后统计连续（不重置）
    if _NSPH_SCALE_STATE.get("m2") is not None:
        payload["nsph_scale_state"] = {
            "m2": _NSPH_SCALE_STATE["m2"].detach().to("cpu", copy=True),
            "bins": int(_NSPH_SCALE_STATE["bins"]),
            "decay": float(_NSPH_SCALE_STATE["decay"]),
        }
    # 2026-12-08 step2286 NaN 事故修复：写盘前最后一道防线。
    # 扫描 model + optimizer_state + ema 的浮点张量；发现非有限则拒绝落盘并
    # 停机（坏 ckpt 一旦落盘，外层会把它当成"干净回滚点"，污染整条续训链）。
    # 默认开；SAKIKO_CKPT_FINITE_GUARD=0 回滚到旧的"无条件写盘"行为。
    if _env_flag("SAKIKO_CKPT_FINITE_GUARD", True):
        _bad = _scan_nonfinite(payload, "ckpt", [])
        if _bad:
            print(f"[CKPT-FINITE-GUARD][fatal] step={step} 检测到 {len(_bad)} 个非有限张量，"
                  f"拒绝写盘: {_bad[:8]}", flush=True)
            raise SystemExit(NAN_HALT_EXIT)
    path = os.path.join(out_dir, filename)
    # 轻量 sidecar：resume 在构建 4B 模型之前就能读到结构开关，避免
    # “ckpt 里 disable 了 patch_norm，手动续训却没传 flag”而静默换图。
    cfg_path = path + ".config.json"
    try:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"step": int(step),
                        "full_head_disable": list(getattr(model.cfg, "full_head_disable", ()) or ()),
                        "patch_subpixel": bool(getattr(model.cfg, "patch_subpixel", False)),
                        "hf_raw_hp": bool(getattr(model.cfg, "hf_raw_hp", False)),
                        "aa_patchify": bool(getattr(model.cfg, "aa_patchify", False)),
                        "mrse": bool(getattr(model.cfg, "mrse_enabled", False)),
                        "mrse_levels": int(getattr(model.cfg, "mrse_levels", 2)),
                        "mrse_projection_dim": int(getattr(model.cfg, "mrse_projection_dim", 128)),
                        "uaap": bool(getattr(model.cfg, "uaap_enabled", False)),
                        "uaap_levels": int(getattr(model.cfg, "uaap_levels", 1)),
                        "uaap_projection_dim": int(getattr(model.cfg, "uaap_projection_dim", 128)),
                        "model": str(getattr(model.cfg, "name", ""))}, f,
                       ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[save][warn] sidecar 写失败 {cfg_path}: {e}", flush=True)
    # 2026-12-08 DPL 旁挂 Shadow 独立 sidecar（不进主 ckpt，避免污染主干结构 / 体积）
    if _DPL_SHADOW is not None:
        try:
            dpl_path = path + ".dpl_shadow.pt"
            torch.save(_DPL_SHADOW.state_dict(), dpl_path)
            print(f"[save][dpl-shadow] {dpl_path} updates={_DPL_SHADOW.n_updates}",
                  flush=True)
        except Exception as e:
            print(f"[save][warn] DPL shadow sidecar 写失败: {e}", flush=True)
    th = threading.Thread(target=_atomic_save, args=(payload, path), daemon=False)
    th.start()
    _save_threads.append(th)
    print(f"[save] {path} step={step} loss={loss:.5f} (async, serialized)", flush=True)


def _nan_halt(step, kind, detail, samplers):
    """首次非有限即停机：不写坏 ckpt，先落盘账本（避免重跑重复发牌），以专用码退出。

    外层守护脚本捕获 NAN_HALT_EXIT 后，回滚到最近一个经过有限性校验的干净
    ckpt 重启。默认启用；置 NAN_HALT=0 可关闭，退回仅打印丢步的历史行为。
    """
    print(f"[NAN-HALT] step={step} kind={kind} {detail} "
          f"-> 停机，不写 ckpt，等待外层回滚", flush=True)
    try:
        for _k, _sp in (samplers or {}).items():
            if hasattr(_sp, "save"):
                _sp.save()
        print(f"[NAN-HALT] 账本已落盘 {len(samplers or {})} 个", flush=True)
    except Exception as _ce:
        print(f"[NAN-HALT][fatal] 账本落盘失败: "
              f"{type(_ce).__name__}: {_ce}", flush=True)
    # 等已在写的 ckpt 线程结束，避免 halt 与写盘交错留下半档
    for _th in _save_threads:
        if _th.is_alive():
            _th.join()
    sys.exit(NAN_HALT_EXIT)


def prune_old(args):
    """仅当 --prune 显式开启才删除旧 checkpoint；阶段末版本在独立目录，不受影响。"""
    pat = os.path.join(args.out, "backbone_step*.pt")
    files = sorted(glob.glob(pat), key=lambda p: int(os.path.basename(p)[13:-3]))
    if len(files) <= args.keep_recent:
        return
    victims = files[:len(files) - args.keep_recent]
    print(f"[prune] 保留最近 {args.keep_recent} 个；待删除 {len(victims)} 个（阶段末版本不受影响）", flush=True)
    for p in victims:
        try:
            os.remove(p)
            print(f"[prune] 已删除 {p}", flush=True)
        except OSError as e:
            print(f"[prune] 删除失败 {p}: {e}", flush=True)


def _parse_sample_steps(raw: str):
    """解析 --sample-at 的逗号分隔步号；非法项只警告，不阻断训练。"""
    out = set()
    for tok in str(raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.add(int(tok))
        except ValueError:
            print(f"[sample][warn] --sample-at 非法步号忽略: {tok}", flush=True)
    return out


def _masked_mean_all(x, mask):
    """F1: 带帧有效掩码的全局均值。mask 形状 [B,1,T,1,1] 或 None。"""
    if mask is None:
        return x.mean()
    w = mask.to(device=x.device, dtype=x.dtype).expand_as(x)
    return (x * w).sum() / w.sum().clamp_min(1.0)


def _masked_mean_spatial(x, mask):
    """F1: 带帧有效掩码的逐样本空间均值，返回 [B]。"""
    if mask is None:
        return x.mean(dim=(1, 2, 3, 4))
    w = mask.to(device=x.device, dtype=x.dtype).expand_as(x)
    return ((x * w).sum(dim=(1, 2, 3, 4))
            / w.sum(dim=(1, 2, 3, 4)).clamp_min(1.0))


def _masked_mean_transition(x, mask):
    """F1: 帧间差分张量 [B,C,T-1,H,W] 的有效转移均值。"""
    if mask is None:
        return x.mean(dim=(1, 2, 3, 4))
    w = (mask[..., 1:, :, :] * mask[..., :-1, :, :]).to(
        device=x.device, dtype=x.dtype).expand_as(x)
    return ((x * w).sum(dim=(1, 2, 3, 4))
            / w.sum(dim=(1, 2, 3, 4)).clamp_min(1.0))


def _masked_cos_x0(pred, target, mask):
    """F1: 逐样本 cos；补齐帧不参与，避免重复尾帧抬高方向分。"""
    if mask is None:
        return torch.nn.functional.cosine_similarity(
            pred.flatten(1), target.flatten(1), dim=1, eps=1e-6)
    w = mask.to(device=pred.device, dtype=pred.dtype)
    return torch.nn.functional.cosine_similarity(
        (pred * w).flatten(1), (target * w).flatten(1), dim=1, eps=1e-6)


def sample_hook(spec, step, args):
    sample_at = _parse_sample_steps(getattr(args, "sample_at", ""))
    if step not in STAGE_ENDS and step not in sample_at:
        return
    print(f"[sample] step={step} ({spec.stage})，固定种子采样检查时序/服从度/崩坏", flush=True)
    if args.sample_cmd:
        env = dict(os.environ)
        env["SAMPLE_STEP"] = str(step)
        env["SAMPLE_STAGE"] = spec.stage
        env["SAMPLE_CKPT"] = os.path.join(args.out, f"backbone_step{step}.pt")
        try:
            subprocess.run(args.sample_cmd, shell=True, env=env, check=False)
        except Exception as e:
            print(f"[sample] 采样命令执行失败: {e}", flush=True)
    else:
        print("[sample] 未配置 --sample-cmd，请人工采样后再进入下一阶段", flush=True)


def scan_zero_init_deadlock(model, verbose=True):
    """零初始化死锁运行期哨兵（2026-12-08 用户亲订防复发）。

    检测模式：某个 Module 同时存在
      (a) 名字含 proj/linear/in_proj/out_proj 的可训练权重，且全零；
      (b) 名字含 gate 的标量/向量参数，且全零；
    且该模块不在白名单（已修的 semantic_token_injector 前面会被 wakeup 唤醒，
    因此不会命中）。命中即视为"建了模块但梯度全断"的死锁，返回问题清单。

    这是独立于开关白名单/接线审计的第三道防线：静态源码扫描有误报，
    本函数在真实模型（权重已从 ckpt 加载、唤醒已执行）上做精确判定。
    """
    problems = []
    # 用全局参数名（含模块路径）扫描，按"去掉最后一段参数名"的前缀归组，
    # 这样 dead.proj.weight（在 dead.proj 子模块）与 dead.gate（在 dead 模块）
    # 能归到同一个 dead 组。注意 gate 前缀是 proj 前缀的父前缀，需向上归并。
    zeros = []
    for full, p in model.named_parameters():
        if not getattr(p, "requires_grad", False) or p.numel() == 0:
            continue
        pl = full.lower()
        try:
            absmax = float(p.detach().float().abs().max())
        except Exception:
            continue
        if absmax != 0.0:
            continue
        kind = None
        if any(s in pl for s in ("proj", "linear")) and p.dim() >= 2:
            kind = "proj"
        elif ("gate" in pl and p.dim() <= 1 and p.numel() <= 16
              and not pl.endswith((".weight", ".bias"))
              and not re.search(r"gate[^.]*\.\d+\.", pl)):
            # 只把"独立门控参数"算作 gate：名如 *.gate / *.pool_gate /
            # *.out_gate / *.residual_gate（0维或[1]）。排除：
            #   full_head.gate_base.2.bias —— Sequential 里 Conv2d 的 bias，
            #   零起步合法、梯度经 gate_base[0] 非零，与 sobel_mod.proj 无梯度关系。
            kind = "gate"
        if kind:
            zeros.append((full, kind))
    # 对每个零 gate，只在【gate 自身所属模块】下找零 proj。
    # 2026-12-08 修复：旧实现逐级缩短前缀到 enc_blocks. 这一层，把
    # sigma_adapter.residual_gate（零起点、proj 非零、梯度能通）与兄弟模块
    # text_cross.o.proj（zero_init_o 刻意零初始化、gate 非零、梯度能通）
    # 误判成"同一模块双零死锁"。真实死锁判据是 proj 与 gate 同属一个模块，
    # 而不是共享一个容器祖先。修正后：gate_module = 去掉参数名后的完整路径，
    # 只匹配该前缀下的零 proj；跨兄弟模块一律不报。
    gate_zeros = [f for f, k in zeros if k == "gate"]
    proj_zeros = [f for f, k in zeros if k == "proj"]
    for gf in gate_zeros:
        gate_module = ".".join(gf.split(".")[:-1])
        matched = [pf for pf in proj_zeros if pf.startswith(gate_module + ".")]
        if matched:
            problems.append((gate_module, matched[:3], [gf]))
    if verbose:
        if problems:
            print(f"[zero-init-guard][FATAL] 检测到 {len(problems)} 个模块"
                  "『输出投影全零 + gate 全零』死锁模式：", flush=True)
            for nm, zp, zg in problems[:10]:
                print(f"  - {nm}: proj={zp} gate={zg}", flush=True)
        else:
            print("[zero-init-guard][OK] 未发现 proj+gate 双零初始化死锁模块", flush=True)
    return problems


def parse_args():
    ap = argparse.ArgumentParser(description="PyraGate 阶段感知训练器（16000 步）")
    ap.add_argument("--model", choices=["tiny", "4b5", "4b5fs", "4b5v3", "4b5helios", "4b5sds"], default="4b5",
                    help="4b5helios=HELIOS-X 双螺旋(HG-ConvGLU FFN+Structure旁路)，从零训练")
    ap.add_argument("--ffn-type", choices=["swiglu", "hg", "st", "hg_a"], default=None,
                    help="FFN 类型覆盖：None=随 model kind；hg/st/hg_a=HG-ConvGLU 各版本")
    ap.add_argument("--helios-dual", action="store_true", default=False,
                    help="强制开启 HELIOS Structure 旁路（4b5helios 默认已开）")
    # 2026-12-01 enable-all：此前这些模块已构造但 CLI 无入口，实际无法启用。
    # 注：--band-cond 已在下方 A1/A3 参数区注册（原 2210 行），此处不再重复定义；
    #     两处均为 action=store_true / 默认 False，删除不改变行为，仅消除 argparse 冲突。
    ap.add_argument("--helios-struct-mem", action="store_true", default=False,
                    help="启用 SDS Structure 链 TemporalStateMemory（零门控起步）")
    ap.add_argument("--helios-ebm-gate", action="store_true", default=False,
                    help="启用 SDS 跨链 EBM 一致性 gate（零门控起步）")
    ap.add_argument("--helios-ebm-energy-weight", type=float, default=0.02,
                    help="2026-12-07 接线修复：EnergyRegularizedCoupling 四项能量对比 loss "
                         "此前只写入 _last_ebm_aux、全仓无读取点（算了没人消费）。"
                         "默认 0.02 接进主 loss；--no-helios-ebm-energy / 置 0 回滚旧口径")
    ap.add_argument("--no-helios-ebm-energy", action="store_true",
                    help="关闭四能量对比 loss（回滚到『算了不消费』的旧口径）")
    ap.add_argument("--full-gated-head", action=argparse.BooleanOptionalAction, default=None,
                    help="启用 FullGatedHead-RPE-Sobel-AA-Pyramid 新输出头；旧LinearHead权重不参与前向。"
                         "三态：不传=按模型工厂默认")
    ap.add_argument("--full-head-groups", type=int, default=4)
    ap.add_argument("--full-head-compress", type=int, default=4)
    ap.add_argument("--full-head-ctx-dim", type=int, default=128)
    ap.add_argument("--full-head-disable", nargs="*", default=[],
                    choices=["cross", "group_mask", "time_mod", "rpe", "sobel",
                             "antialias", "pyramid", "frame_aux", "head_scale", "vmag",
                             "pre_proj_scale", "final_weight_clamp",
                             "dualact_norm", "dualact_gate", "patch_norm",
                             "bandnorm_dc", "bandnorm_res", "hf_gen"],
                    help="消融开关：关闭指定子模块，其余保持开启")
    ap.add_argument("--hf-gen", action=argparse.BooleanOptionalAction, default=True,
                    help="启用 patch 内高频残差头（零初始化，需 x0-hp-loss>0 或 hf Lagrange 才训练）")
    ap.add_argument("--patch-subpixel", action=argparse.BooleanOptionalAction, default=False,
                    help="B：patchify 旁路 2×2 子像素残差（零初始化，默认关；从零训练建议开）")
    ap.add_argument("--hf-raw-hp", action=argparse.BooleanOptionalAction, default=False,
                    help="A：hf_gen 直连 raw xt 的 patch 内高通（零初始化，默认关；从零训练建议开）")
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS, help="上限步号，默认 16000")
    ap.add_argument("--until-step", type=int, default=TOTAL_STEPS,
                    help="本次跑到第几步停（例如先只跑 4000）")
    # 2026-12-11 用户亲订：b=2/a=1（有效 batch 2），与 launcher 默认值同源。
    # 回滚：--accum 2（有效 4）/ --accum 4（有效 8）。
    ap.add_argument("--accum", type=int, default=1)
    # 与 accum 的关系：有效 batch = micro_batch × accum。
    # 注意：DiT 内无跨样本算子（无 BatchNorm），故 (micro_batch=2, accum=1) 与
    # (micro_batch=1, accum=2) 梯度数学等价；前者提升单次前向的 GPU 利用率。
    # 回滚：--micro-batch 1 恢复旧的串行 micro 口径。
    ap.add_argument("--micro-batch", type=int, default=2,
                    help="每个 micro 内并行样本数（默认 2；>1 时每 micro 取 N 个不同素材拼批）")
    ap.add_argument("--mem-frac", type=float, default=0.93)
    ap.add_argument("--fused-ops", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="启用 AdaLN/RoPE/门控残差融合算子（默认继承 SAKIKO_FUSED_OPS 环境变量）")
    ap.add_argument("--torch-compile", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="torch.compile 主干前向，默认开启；--no-torch-compile 或 "
                         "PYRAGATE_TORCH_COMPILE=0 可回滚到 eager")
    ap.add_argument("--compile-mode", choices=["default", "reduce-overhead", "none"],
                    default=os.environ.get("PYRAGATE_COMPILE_MODE", "default"),
                    help="默认 default（只做 Inductor 融合，安全加速）；"
                         "reduce-overhead=HIP Graph 捕获，ROCm+graph break 下实测卡住，"
                         "仅作显式实验选项；none=关闭。失败自动回退 eager")
    ap.add_argument("--no-ckpt", action="store_true",
                    help="不写 checkpoint 文件；梯度检查点由 --no-grad-ckpt 单独控制")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="关闭梯度检查点（用显存换速度；默认开启，适配 21GB 显卡）")
    ap.add_argument("--ckpt-last-dec-off", type=int, default=0,
                    help="最后 N 个 decoder block 不做梯度检查点（显存换速度，默认 0）")
    ap.add_argument("--ckpt-skip-bottleneck", action="store_true",
                    help="bottleneck 6 层不做梯度检查点（显存换速度）")
    ap.add_argument("--out", default="ckpt_resume500")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--no-aux-decimate", action="store_true",
                    help="回滚开关：重辅助项(x0f WPT / redundancy)恢复每个 micro 都算。"
                         "默认关闭=每 accum 个 micro 算一次；loss 与 metric 已按口径"
                         "乘回 decimate 倍，有效权重与原行为一致")
    # 2026-12-08 用户亲订：默认改为 Adafactor + LR Decay + Raw，不维护 EMA shadow。
    # 理由：CPU 常驻省 6.2GB、ckpt 省 6.2GB、免每 5 步 6.2GB PCIe 拷贝；
    # 且 step2200 看图显示 EMA 档「更碎更糊」，本身在损害细节。
    # 回滚：--ema 恢复 0.999 EMA；--ema-decay 可显式覆盖任意值。
    ap.add_argument("--ema", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="默认关：不维护 EMA shadow（Raw 权重直接评测）。"
                         "--ema 恢复旧 0.999 EMA（含 ckpt 里的 ema_state）")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA 衰减；默认 0=关闭。--ema 时自动设 0.999，"
                         "显式给值可覆盖（会触发配方守卫）")
    ap.add_argument("--ema-every", type=int, default=5,
                    help="每 N 个 optimizer step 更新一次 EMA，减少 6GB PCIe 拷贝")
    ap.add_argument("--ema-save-final-only", action=argparse.BooleanOptionalAction,
                    default=True, help="只在 --until-step 的 ckpt 里写 EMA 权重")
    ap.add_argument("--resume", default="", help="从 checkpoint 续训（恢复 step 号）")
    ap.add_argument("--warmstart", default="", help="M85 warmstart（仅从零开始时有意义）")
    ap.add_argument("--warmstart-mode", choices=["full", "modulation"], default="modulation",
                    help="full=原 42 项（会覆盖 patchify/head/t_embed/cond_proj）；"
                         "modulation=只注入教师 AdaLN 表 + ada_embedder.3（默认，保留学生主头方向）")
    ap.add_argument("--init-std", type=float, default=0.02)
    ap.add_argument("--freeze-spectral-after", type=int, default=100)
    ap.add_argument("--cycle-steps", type=int, default=0, help=">0 时跑满主动 exit(43)")
    ap.add_argument("--cache-flush-every", type=int, default=4,
                    help="每 N 步 torch.cuda.empty_cache() 归还 allocator 碎片（默认4；0=回滚）")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=1e-2,
                    help="Adafactor 的 weight_decay；P5 阶段临时用 1.5e-2")
    ap.add_argument("--gate-lr", type=float, default=2.5e-4,
                    help="门控参数独立 AdamW 的 lr；门控 fp32，绕开 Adafactor eps2。"
                         "默认 2.5e-4（与 run_auto_segment.ps1 GateLR=0.00025 对齐）；"
                         "5e-4 实测每步门控+5e-4，600 步会把 local gate 从 0.02 推到 0.32；"
                         "1e-4 更适合「已有 0.02~0.1 初值」的续训。")
    ap.add_argument("--gate-wd", type=float, default=0.0,
                    help="门控参数 weight decay；默认 0，避免把刚打开的门又拉回 0")
    ap.add_argument("--head-lr", type=float, default=2e-3,
                    help="full_gated_head 独立 lr。头参数 bf16 且初始权重 RMS≈2e-4，"
                         "主 lr 1e-4 时 Adafactor 步长落在 bf16 量子以下，头等于冻死；"
                         "2e-3 让 final/pyramid/SSM 支路在 400 步内真正长起来。")
    # 2026-11-30 N11 → R4 修正：默认值保持历史 0（A3 等 --band-heads 实验依赖
    # 冻结 base），不擅自改成 1e-3。历史 launcher 1e-3/1e-4/3e-5 都用过，
    # 具体值由 launcher 显式传；SDS 从零训练的 launcher 传 1e-3。
    # 若 default 0 且组内确实有零初始化可训张量，audit 会硬拦截并提示。
    ap.add_argument("--head-final-lr", type=float, default=0.0,
                    help="final_proj.weight + pre_proj_scale 的独立 AdamW lr；"
                         "默认 0=冻结（A3 --band-heads 依赖）。从零训练请显式给值"
                         "（SDS launcher 用 1e-3）。1e-4 曾实测崩坏，需谨慎。")
    ap.add_argument("--confirm-frozen-head-final", action="store_true",
                    help="显式确认冻结 head_final 组（绕过 audit 的零初始化死锁拦截）；"
                         "仅在 A3 冻结 base / 续训冻结输出投影等有意场景使用")
    ap.add_argument("--head-wd", type=float, default=1e-2,
                    help="full_gated_head weight decay；方案要求 ≤0.01")
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="阶段1热启动：冻结 full_head 之外的全部主干参数，仅训输出头")
    ap.add_argument("--freeze-param-file", default="",
                    help="按行读取参数名并冻结；用于 hotstart 新图新增模块的 stage-1 冻结表")
    ap.add_argument("--new-module-lr", type=float, default=2e-4,
                    help="v3.2 新模块 AdamW lr；stage-2 建议为主干 lr 的 1/3~1/5")
    ap.add_argument("--new-gate-warmup", type=int, default=0,
                    help="新模块 residual_gate 线性 warmup 步数；0=不调度。"
                         "仅调度 *residual_gate / style_encoder.out_gate，不碰旧门控")
    ap.add_argument("--new-gate-target", type=float, default=1.0,
                    help="warmup 结束后的 gate 目标值；sigma/AdaLN 使用原始标量，"
                         "style_encoder 仍走 tanh")
    ap.add_argument("--new-gate-start", type=int, default=0,
                    help="warmup 起始 step；0=本次 resume 的首步")
    ap.add_argument("--lazy-guard", action="store_true",
                    help="训练内懒化断言：检查 x0hat 的 std 比和 cos，退化时按 "
                         "--lazy-guard-action 报警或直接终止")
    ap.add_argument("--lazy-guard-warmup", type=int, default=20,
                    help="从本次 resume 首步起多少步后开始强制断言")
    ap.add_argument("--lazy-guard-min-std-ratio", type=float, default=0.35,
                    help="x0hat/x0 的全局 std 比下限")
    ap.add_argument("--lazy-guard-min-cos", type=float, default=0.20,
                    help="x0hat 与真 x0 的 cosine 下限")
    ap.add_argument("--lazy-guard-min-out-rms", type=float, default=0.01,
                    help="模型输出 RMS 下限（若模型暴露 _last_out_rms）")
    ap.add_argument("--lazy-guard-action", choices=["warn", "raise"], default="raise",
                    help="断言失败动作：raise=立即终止（默认），warn=仅记录")
    ap.add_argument("--lazy-guard-log-every", type=int, default=20,
                    help="懒化指标打印间隔（optimizer step）")
    ap.add_argument("--train-mod-only", action="store_true",
                    help="阶段1更严格：只训内嵌 Dual-Act 新增模块"
                         "（band_norm/dualact_gate/patch_norm），其余全冻")
    ap.add_argument("--head-alpha-min", type=float, default=0.08,
                    help="head.alpha 下限；alpha 是 fused 残差缩放，掉到 0.004 等于"
                         "SSM/金字塔/Sobel 全断，每步 optimizer.step 后强制 clamp_min")
    ap.add_argument("--reset-high-out", action="store_true",
                    help="续训前把 full_head.high_out 清零：旧高流是固定 2x2 高通，"
                         "σ=1 时可绕过 final_proj 零初始化直接复制输入高频；清零后"
                         "高流从零残差开始学，不再短路主干。")
    ap.add_argument("--lr-scale", type=float, default=20.0,
                    help="调度表 lr 的整体放大系数。原因：本机 Adafactor 的更新是 "
                         "α=max(eps2,RMS(θ))*lr，等价于「lr×权重RMS」——权重 RMS≈0.02 时"
                         "实际步长只有标称 lr 的 1/50。放大 20× 后有效步长≈标称 lr 的 0.4×，"
                         "仍在 Adam 常规量级之内。")
    ap.add_argument("--opt-eps1", type=float, default=1e-12,
                    help="Adafactor 分母下限 eps1。**不能设 1e-30**：这版实现会把 eps1 平方"
                         "（clamp(min=eps1²)）再 rsqrt，1e-60 在 fp32 下直接下溢成 0，"
                         "rsqrt(0)=inf，inf×grad(0)=NaN —— 实测一步就把 patchify 打成 NaN。"
                         "1e-12 平方后 1e-24 仍可表示，且对正常梯度不生效。")
    ap.add_argument("--opt-eps2", type=float, default=1e-3,
                    help="Adafactor **参数尺度下限** eps2：本机这版实现的更新是 "
                         "α=max(eps2, RMS(θ))*min(lr,1/sqrt(t))，再乘归一化更新。"
                         "**实测**：eps2=1e-30 时零初始化参数的 α=1e-30*lr≈5e-37，"
                         "head 梯度 0.0115 却只挪 7.35e-37 —— 所有零初始化门控/主头"
                         "永久冻结（200 步「权重不动」的真正主因）。"
                         "eps2=1.0 太热（每元素步长≈lr，门控一步推满）；"
                         "取 1e-3（Adafactor 默认）：零参数 α=1e-3*lr 可起步，"
                         "正常参数 α≈RMS*lr≈0.02*lr，再靠 --lr-scale 补偿。")
    ap.add_argument("--opt-var-floor", type=float, default=0.0,
                    help="Adafactor row_var/col_var 绝对下限。默认 0=关闭。"
                         "⚠ 1e-8 会反向压更新：factorized v≈row_mean，sqrt(v)≈1e-4，"
                         "更新被压到 1e-8 级，FFN 200 步只有 1.8e-7 相对位移；"
                         "0 时正常二阶矩≈grad²≈1e-14，sqrt(v)≈1e-7，FFN 200 步位移 1.51%%。"
                         "宁可 0 + weight-health 硬中止，也不要用绝对 floor 把主干锁死。")
    ap.add_argument("--weight-health-max", type=float, default=100.0,
                    help="每 N 步扫描权重绝对值；超过该值立即中止，避免 1e23 坏 ckpt 落盘。0=关闭。")
    ap.add_argument("--weight-check-every", type=int, default=50,
                    help="权重健康扫描间隔（步）；<=0 关闭。")

    ap.add_argument("--opt-foreach", action=argparse.BooleanOptionalAction, default=False,
                    help="Adafactor foreach 批量算子。默认关闭：本机 21GB 实测全量 foreach "
                         "在 accum1/2 均 OOM；chunks4/8 虽能跑但 4.3-5.2s/step，慢于 for-loop "
                         "3.2-3.4s。保留开关仅供实验。")
    ap.add_argument("--opt-foreach-chunks", type=int, default=4,
                    help="foreach 时按 numel 把主参数切成 N 个 param group，逐组 step；"
                         "21GB 卡单组全量 foreach 会 OOM，分块可压低临时峰值。")
    # 2026-11-24：torch 2.9.1+rocm7.2.1 的 Adafactor 构造函数没有 factorized 参数；
    # 源码 _adafactor.py 内部固定：dim>1 走 row/col 因子分解，dim==1 走标量二阶矩。
    # 这不是可开关项，`--opt-factorized` 不存在，避免误以为能关闭。
    ap.add_argument("--cond-mode", choices=["fixed", "random"], default="fixed",
                    help="fixed=真实t正弦嵌入+真文本（若给 text-emb-dir）/零文本+显式sigma（修复版）；"
                         "random=旧随机高斯（复现bug用）")
    ap.add_argument("--text-emb-dir", default="",
                    help="离线 UMT5 真文本缓存目录（与 ds1/ds2 文件同名 .pt）；"
                         "给了就严格读取，缺失/全零直接失败，不再回退 zeros")
    ap.add_argument("--no-self-text", dest="self_text", action="store_false", default=True,
                    help="关闭 P1 自监督阶段的真文本条件（回退零文本，仅用于对消融）；"
                         "默认开启：self 阶段按 latent 文件名读同 stem 的 UMT5 文本")
    # ---- 噪声档采样（2026-11-23 对齐教师）----
    # 教师 ComfyUI 侧 ModelSamplingDiscreteFlow：sigma = shift·u/(1+(shift-1)·u)，
    # u 为线性步进比例，shift 由 WAN21_T2V/WAN22_T2V 默认 8.0（comfy/supported_models.py:1337）。
    # 故「教师非均匀」= u~U(0,1) 映射后 sigma 向高噪端集中（均值 0.80，而均匀采样是 0.50）。
    # 目标 v=ε−x0 与 sigma 无关，故零预测基线（1+E[x0²]）不变，验收线仍可比。
    ap.add_argument("--t-sched", choices=["teacher", "uniform"], default="teacher",
                    help="teacher=按教师 shift 映射采样 sigma；uniform=旧均匀采样（对照组）")
    ap.add_argument("--t-shift", type=float, default=8.0,
                    help="教师 flow shift（Wan2.1/2.2 T2V 默认 8.0）")
    ap.add_argument("--t-sigma-min", type=float, default=0.0,
                    help="sigma 采样下限；>0 时可做高噪区间专属训练（如 0.5）")
    ap.add_argument("--t-sigma-max", type=float, default=1.0,
                    help="sigma 采样上限；<1 时可做低噪区间专属训练")
    ap.add_argument("--t-high-ratio", type=float, default=0.0,
                    help="混合采样中高噪段占比（0=关闭；0.8=80%% 样本取 [0.5,1]，"
                         "其余取 [0,0.5)）")
    ap.add_argument("--sigma-band-quota", default="",
                    help="σ 多段配额，如 '0.0-0.3:0.15,0.3-0.8:0.45,0.8-1.0:0.40'；"
                         "给了就按段内均匀采样，优先于 --t-high-ratio；空=关")
    ap.add_argument("--sigma-audit-every", type=int, default=0,
                    help="每 N 步打印 batch 的 σ 均值/高σ占比；0=关")
    ap.add_argument("--patch-mean-loss", type=float, default=0.0,
                    help="额外对 x0hat 与 x0 的 2x2 patch 均值做 MSE 的权重（>0 启用；"
                         "直接优化 32px 方块对应的 token 均值，不依赖低通平滑）")
    ap.add_argument("--anti-collapse", type=float, default=0.0,
                    help="非对称防偏好/防方块权重：只惩罚 x0hat 的 2x2 patch 内细节方差"
                         "低于目标（欠细节），不惩罚高于目标；0=关闭")
    ap.add_argument("--frame-diff-ratio-loss", type=float, default=0.0,
                    help="帧复制/静态塌缩正则：预测帧间差分均值 / 真实帧间差分均值"
                         "低于 target 时单边惩罚；0=关闭")
    ap.add_argument("--frame-diff-ratio-target", type=float, default=0.60,
                    help="允许的最小 pred/real 帧间差分比（默认 0.60，只罚更低）")
    ap.add_argument("--shortcut-audit-every", type=int, default=0,
                    help="每 N 步做一次 no-grad 偷懒审计（patch 内细节/帧差分/高频）；0=关闭")
    ap.add_argument("--shortcut-audit-warmup", type=int, default=50,
                    help="审计硬断言从第 N 步后生效（默认 50）")
    ap.add_argument("--shortcut-min-patch-ratio", type=float, default=0.20,
                    help="审计：pred 2x2 patch 内 std / 全局 std 的下限")
    ap.add_argument("--shortcut-min-frame-diff-ratio", type=float, default=0.35,
                    help="审计：pred/real 帧间差分比下限")
    ap.add_argument("--shortcut-min-hf-ratio", type=float, default=0.50,
                    help="审计：pred/real 2x2 patch 高频 std 比下限")
    ap.add_argument("--shortcut-hard-fail", action="store_true",
                    help="审计指标低于阈值时直接中止训练（默认只 WARN）")
    ap.add_argument("--lagrange-constraints", default="",
                    help="自适应 λ 约束，逗号分隔：patch,hf,fdiff；空=关")
    ap.add_argument("--lagrange-mode", choices=("add", "replace"), default="add",
                    help="add=在现有固定权重上追加；replace=取代对应固定权重")
    ap.add_argument("--lagrange-lr", type=float, default=0.02,
                    help="λ 积分更新步长（每个 update-every 生效）")
    ap.add_argument("--lagrange-kp", type=float, default=0.10,
                    help="PI 的比例项系数；0=纯积分")
    ap.add_argument("--lagrange-lambda-max", type=float, default=2.0,
                    help="λ 上限，防止单个约束吃掉主 loss")
    ap.add_argument("--lagrange-ema", type=float, default=0.90,
                    help="约束指标 EMA 系数")
    ap.add_argument("--lagrange-update-every", type=int, default=4,
                    help="每 N 步更新一次 λ")
    ap.add_argument("--lagrange-max-growth", type=float, default=0.60,
                    help="λ 单次更新相对上次的最大涨幅；0.6=最多 +60%%；<0=关闭涨幅帽")
    ap.add_argument("--lagrange-bootstrap", type=float, default=0.01,
                    help="λ=0 时首次允许的绝对增量；否则 0×(1+growth)=0 会永久锁死")
    ap.add_argument("--lagrange-spike-loss-ratio", type=float, default=1.5,
                    help="当前 step_loss 超过上次 λ 更新时的 N 倍则跳过本次 λ 更新；0=关闭尖峰跳过")
    ap.add_argument("--lagrange-spike-min-loss", type=float, default=0.0,
                    help="尖峰跳过只在该步 loss 高于此绝对值时生效，防止小 loss 抖动误触发")
    ap.add_argument("--lagrange-patch-target", type=float, default=0.25,
                    help="patch 内 std / 全局 std 的下限")
    ap.add_argument("--lagrange-hf-target", type=float, default=0.50,
                    help="pred/real 2x2 patch 内 std 比下限")
    ap.add_argument("--lagrange-fdiff-target", type=float, default=0.60,
                    help="pred/real 帧间差分比下限")
    ap.add_argument("--msc-weight", type=float, default=0.0,
                    help="多 σ encoder 特征一致性权重；0=关")
    ap.add_argument("--msc-every", type=int, default=8,
                    help="每 N 步做一次多 σ 对比（第二前向 no-grad）。"
                         "2026-12-09 默认 4→8 降频提速（实测第二前向是主要耗时）；回滚传 4")
    ap.add_argument("--msc-sigma", type=float, default=0.50,
                    help="对比的低 σ 锚点；主分支 σ 低于 --msc-min-sigma 时跳过")
    ap.add_argument("--msc-min-sigma", type=float, default=0.30,
                    help="主分支 σ 低于此值不做多 σ 一致性")
    ap.add_argument("--msc-warmup", type=int, default=0,
                    help="从第 N 步后启用")
    ap.add_argument("--detail-aux", type=float, default=0.0,
                    help="细节头独立高频监督权重：让 -sigma*dv 直接拟合 x0 的 2x2 patch "
                         "高频残差；0=关闭（只在 anti 长期偏高时启用）")
    ap.add_argument("--frame-aux", type=float, default=0.05,
                    help="FullGatedHead 训练帧间平滑 L1 权重；推理无开销")
    ap.add_argument("--token-bd-loss", type=float, default=0.02,
                    help="Token-Boundary 梯度连续性损失权重：只约束低频通道的"
                         "相邻差分连续；高频通道允许边缘跳变")
    ap.add_argument("--corr-loss", type=float, default=0.05,
                    help="相邻 patch-mean 余弦缺陷(1-corr)的单边损失权重；随机20%%位置采样")
    ap.add_argument("--corr-target-min", type=float, default=0.0,
                    help="已废弃的双向 band 下界，必须为 0；非 0 会拒绝训练，防止反向降低相关性")
    ap.add_argument("--corr-target-max", type=float, default=0.10,
                    help="corr_defect=1-Pearson(相邻 patch mean) 的软上限；"
                         "真实 holdout 参考 corr≈0.904 → defect≈0.096，默认 0.10，"
                         "只有高于它才惩罚")
    ap.add_argument("--token-bd-floor", type=float, default=0.30,
                    help="tbd 软下限；低于它时加小权重把它托回 0.3 左右，"
                         "防止 corr 引导把二阶差分一起压平")
    ap.add_argument("--token-bd-floor-loss", type=float, default=0.01,
                    help="tbd 下限 hinge 权重；只托底，不替代主 tbd 项")
    ap.add_argument("--vmag-loss", type=float, default=0.02,
                    help="D：sigma 感知 RMS 门控权重（1801-2000 由 --rms-warmup-weight 覆盖）；"
                         "推理关闭、不新增可学习参数")
    ap.add_argument("--rms-warmup-weight", type=float, default=0.07,
                    help="D 预热段 RMS 门控权重（默认 0.07）")
    ap.add_argument("--rms-warmup-until", type=int, default=2000,
                    help="RMS 预热权重的截止步（含），之后回落到 --vmag-loss")
    ap.add_argument("--corr-warmup-weight", type=float, default=0.03,
                    help="C 预热段 corr band 基础权重（默认 0.03），之后恢复 --corr-loss")
    ap.add_argument("--corr-amp-gate", type=float, default=3.0,
                    help="corr 与 RMS 联动增益：w=base*sigmoid(g*(rms-target))；"
                         "幅值低于目标时自动给 corr 让路；0=固定权重")
    ap.add_argument("--std-loss", type=float, default=0.0,
                    help="全局 latent std 单边 L2 托底权重：只罚 std 低于目标 0.95 倍的部分，"
                         "防止 corr 把画面压灰；0=关闭")
    ap.add_argument("--x0-target", choices=("real", "teacher"), default="real",
                    help="x0 监督目标：real=真实 latent；teacher=教师去噪估计 noise-v_teacher"
                         "（真蒸馏，软目标带布局）。teacher 需要 ds2 缓存含 v_teacher。")
    ap.add_argument("--x0-loss", type=float, default=0.0,
                    help="配对 x0 重建 MSE 权重：x0hat=xt-σ*pred，直接对同一 x0 监督；"
                         "v-MSE 可被输入高通短路，x0-MSE 不会。建议 0.5。")
    ap.add_argument("--x0-hp-loss", type=float, default=0.0,
                    help="x0 的 2x2 patch 内高通 MSE 权重：专门防 x0hat 退化成 patch 均值/"
                         "色块；建议 0.1~0.2，与 --x0-loss 配套。")
    # 2026-12-06 用户拍板：三项辅助损失口径直接定型、不跑消融，默认开启。
    # 关闭用 --no-*-loss（BooleanOptionalAction 默认 True）。权重 0 也等效关闭。
    ap.add_argument("--structure-loss", action=argparse.BooleanOptionalAction,
                    default=True, help="SDS-X L_structure 空间梯度对齐（默认开；真实 x0 "
                                       "梯度为 target，ref detach）")
    ap.add_argument("--structure-weight", type=float, default=0.05,
                    help="L_structure 权重（默认 0.05）")
    # 2026-12-07 用户亲订：结构 loss 鲁棒化 + 二阶差分 + CLSC-lite（默认全开，可回滚）。
    ap.add_argument("--structure-cauchy-c", type=float, default=0.1,
                    help="一阶结构梯度 loss 的 Cauchy 阈值 c（默认 0.1；<=0 回退纯 MSE）。"
                         "实测异常残差下 MSE 涨 2x 而 Cauchy 不变，鲁棒性生效。")
    ap.add_argument("--second-order-weight", type=float, default=0.02,
                    help="二阶差分（拉普拉斯）对齐 loss 权重（默认 0.02；0=关，回滚旧口径）")
    ap.add_argument("--clsc-weight", type=float, default=0.02,
                    help="CLSC-lite 跨层关系一致性权重（默认 0.02；0=关）。"
                         "用 encoder 第4层 tap 与末端特征的关系矩阵对齐，stop-gradient 教师侧")
    ap.add_argument("--causal-loss", action=argparse.BooleanOptionalAction,
                    default=True, help="SDS-X L_causal 相邻帧差代理（默认开；真实相邻帧差"
                                       "为 target，非因果三元组标注）")
    ap.add_argument("--causal-weight", type=float, default=0.05,
                    help="L_causal 权重（默认 0.05）")
    ap.add_argument("--redundancy-loss", action=argparse.BooleanOptionalAction,
                    default=True, help="SDS-X L_redundancy latent 通道去相关代理（默认开；"
                                       "非 SCF 包级冗余）")
    ap.add_argument("--redundancy-weight", type=float, default=0.02,
                    help="L_redundancy 权重（默认 0.02）")
    ap.add_argument("--x0-sigma-weight", action="store_true",
                    help="x0/x0hp 损失按当前 σ 加权（σ=1 全权重，σ=0.1 约 0.1）。"
                         "不开启时低 σ 梯度天然放大 1/σ，会把主干训练偏向低噪细化。")
    ap.add_argument("--x0-high-sigma-weight", type=float, default=0.0,
                    help="高 σ 段 x0 权重下限；0=关闭。hybrid_loss 下 x0 权重为 1-σ，"
                         "σ0.98 只剩 0.02，高 σ 几乎只学 v。设 0.5 可强制高 σ 也直接"
                         "监督 x0 布局。")
    ap.add_argument("--x0-high-sigma-threshold", type=float, default=0.7,
                    help="启用高 σ x0 权重下限的 σ 阈值（默认 0.7）")
    ap.add_argument("--frame-mask-padded", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="F1: 9f→13f 复制补齐帧不参与 loss。默认开；"
                         "--no-frame-mask-padded 可回退旧等权行为。")
    ap.add_argument("--x0-coarse-weight", type=float, default=0.0,
                    help="高σ coarse x0 loss：latent 先 2×2 avg-pool 再算 MSE；"
                         "0=关，不新增参数头")
    ap.add_argument("--x0-coarse-sigma", type=float, default=0.75,
                    help="coarse x0 只对 σ≥该值的样本生效，默认 0.75")
    ap.add_argument("--x0-hi-cos-balance", type=float, default=0.0,
                    help="高σ逐样本方向平衡：按 (1-cos_x0) 的滑动窗口难度放大 x0 权重；"
                         "0=关。只作用于 σ≥threshold 的样本。")
    ap.add_argument("--x0-hi-cos-balance-power", type=float, default=2.0,
                    help="难度倍率幂次；2=低 cos 样本获得更强权重")
    ap.add_argument("--x0-hi-balance-window", type=int, default=20,
                    help="每样本高σ cos 滑动窗口长度")
    ap.add_argument("--x0-hi-balance-max", type=float, default=2.5,
                    help="动态难样本权重上限")
    ap.add_argument("--x0-hi-balance-min", type=float, default=1.0,
                    help="动态难样本权重下限；1.0=不压低易样本")
    ap.add_argument("--x0-hi-balance-threshold", type=float, default=0.8,
                    help="动态均衡只在 σ≥该值时生效")
    ap.add_argument("--hi-grad-clip", type=float, default=0.0,
                    help="高σ x0 分支保护上限；0=关。F3: 小于 --grad-clip 时不再"
                         "缩小高σ分支，只按 --grad-clip 处理，避免系统性压低高σ步长；"
                         "高σ权重请用 --x0-high-sigma-weight / --min-snr-gamma 显式联动。")
    ap.add_argument("--x0-cos-high-weight", type=float, default=0.0,
                    help="高 σ 段 x0 cosine 方向损失权重；0=关闭。只约束方向，"
                         "不替代 x0 MSE/幅值正则；建议 0.2 起。")
    ap.add_argument("--x0-cos-high-threshold", type=float, default=0.7,
                    help="启用高 σ cosine 损失的 σ 阈值（默认 0.7）")
    ap.add_argument("--predict-x0", action="store_true",
                    help="参数化切换：模型输出直接当 x0（而非 v）。v 由 (xt-x0)/σ 反推。"
                         "高 σ 下强制网络输出画面布局，堵死‘复制噪声刷 cos’的捷径。")
    ap.add_argument("--v-loss-weight", type=float, default=1.0,
                    help="v-MSE 权重；--predict-x0 或 x0 主导训练时可降到 0.1 以下")
    ap.add_argument("--x0-dc-loss", type=float, default=0.0,
                    help="x0hat 的 DC 正则权重：按 (T,H,W) 求每样本每通道均值，罚其平方。"
                         "专门打断“整幅 latent 被拉出全局亮度偏移”的塌缩；建议 0.1~0.3。")
    ap.add_argument("--x0-std-loss", type=float, default=0.0,
                    help="x0hat 幅值匹配权重：每样本每通道 std 与真实 x0 的 std 做 MSE，"
                         "防止 std 虚高/被压平；建议 0.1。")
    ap.add_argument("--x0-fourier-loss", type=float, default=0.0,
                    help="x0-only 5D Fourier 三频带匹配损失权重；0=关闭。"
                         "启用时只接受 [0.1,0.2]，按样本总能量归一化，"
                         "只作用于 x0hat/x0，不作用于 v。")
    # 2026-11-30 阶段1最小拆分：旧 --x0-fourier-loss 按 SAKIKO_SPECTRUM_BACKEND
    # 二选一（默认 wpt），无法独立消融。新增两个独立、默认关闭的权重，
    # 只用于 B0-B3 归因；旧参数语义与旧校验完全不变，不改正式默认配置。
    ap.add_argument("--x0-fft-loss", type=float, default=0.0,
                    help="独立 FFT/Fourier 频带损失权重；0=关闭。"
                         "与 --x0-fourier-loss 互不替代，可叠加；合法 0 或 [0.001,0.3]。")
    ap.add_argument("--x0-wpt-loss", type=float, default=0.0,
                    help="独立 WPT 局部频带损失权重；0=关闭。"
                         "与 --x0-fourier-loss 互不替代，可叠加；合法 0 或 [0.001,0.3]。")
    # 2026-11-30 DTCWPT：双树复小波包（Tree A 标准 Haar + Tree B 半采样偏移），
    # 局部能量平移敏感度比单树 Haar 低约 27%。默认 0，不改任何既有配置。
    ap.add_argument("--x0-dtcwpt-loss", type=float, default=0.0,
                    help="独立 DTCWPT 双树复小波包损失权重；0=关闭。"
                         "与 FFT/WPT 独立可叠加；合法 0 或 [0.001,0.3]。")
    ap.add_argument("--dtcwpt-shift", type=int, default=1,
                    help="DTCWPT Tree B 相对 Tree A 的采样偏移；默认 1。")
    ap.add_argument("--flat-penalty", type=float, default=0.01,
                    help="flat_ratio 软惩罚权重：只罚 flat>--flat-target 的部分")
    ap.add_argument("--flat-target", type=float, default=1.2,
                    help="flat_ratio 软惩罚阈值")
    ap.add_argument("--final-grad-boost", type=float, default=4.0,
                    help="final_proj 梯度低于阈值时的 boost 倍数")
    ap.add_argument("--final-grad-min", type=float, default=1e-6,
                    help="final_proj 梯度范数低于此值时触发 boost")
    ap.add_argument("--final-grad-boost-until", type=int, default=2000,
                    help="final_proj 梯度 boost 截止步（含）")
    ap.add_argument("--skip-reg", type=float, default=0.0,
                    help="skip alpha 弱正则权重：单边 hinge，只压 alpha>target 的部分；"
                         "0=关闭")
    ap.add_argument("--skip-reg-target", type=float, default=0.95,
                    help="skip alpha 正则目标上界（默认0.95，仍接近全开，不是关死）")
    ap.add_argument("--boundary-loss", type=float, default=0.0,
                    help="分块边界一致性损失权重：只罚 latent 上 2px（画面32px）patch "
                         "接缝处的周期梯度尖峰；0=关闭")
    ap.add_argument("--boundary-margin", type=float, default=1.25,
                    help="接缝/内部梯度比超过该值才罚（分母 detach，只回传接缝）")
    ap.add_argument("--patch-boundary-loss", type=float, default=0.0,
                    help="32px patch 均值边界超额损失权重：相邻 2x2 token 均值的跳变"
                         "超过干净目标同位置跳变的 margin 倍才罚；直接压 32px 块边界，"
                         "不要求块内平滑，0=关闭")
    ap.add_argument("--patch-boundary-margin", type=float, default=1.15,
                    help="patch 均值边界允许相对目标跳变的倍数（默认1.15）")
    ap.add_argument("--dpl-shadow", dest="dpl_shadow", action="store_true", default=True,
                    help="DPL 旁挂 Shadow 学习：跟随主线每步从 enc hidden（detach）独立学"
                         "结构残差/时间/关系，不进正式输出、不污染主干梯度。默认开启；"
                         "--no-dpl-shadow 回滚为零开销 no-op")
    ap.add_argument("--no-dpl-shadow", dest="dpl_shadow", action="store_false")
    ap.add_argument("--dpl-shadow-lr", type=float, default=3e-4,
                    help="DPL shadow 独立学习率（默认 3e-4；与主干解耦）")
    ap.add_argument("--dpl-act", dest="dpl_act", action="store_true", default=True,
                    help="DPL ACT 抗塌缩：rho 硬上界 0.1 + coupling warmup + "
                         "VICReg 方差/协方差 + 群体正交 + SIGReg，默认跟随 shadow 开启；"
                         "--no-dpl-act 或 PYRAGATE_DPL_ACT=0 回滚旧目标")
    ap.add_argument("--no-dpl-act", dest="dpl_act", action="store_false")
    ap.add_argument("--dpl-act-lam-var", type=float, default=0.05,
                    help="ACT VICReg 方差项权重（默认 0.05；0=关该项）")
    ap.add_argument("--dpl-act-lam-cov", type=float, default=0.05,
                    help="ACT VICReg 协方差去冗余项权重（默认 0.05；0=关该项）")
    ap.add_argument("--dpl-act-lam-orth", type=float, default=0.01,
                    help="ACT 群体正交正则权重（默认 0.01；0=关该项）")
    ap.add_argument("--dpl-act-rho-max", type=float, default=0.9,
                    help="ACT rho 硬上界（默认 0.9；仅影响监控/约束口径）")
    ap.add_argument("--gnorm-skip", type=float, default=15.0,
                    help="预裁剪梯度范数超过该值时跳过本步 optimizer.step（不更新权重），"
                         "用于防单步尖峰把模型推向坏模式；默认 15.0 常开，"
                         "0=关闭（仍保留 clip=1.0）")
    ap.add_argument("--grad-clip", type=float, default=1.0,
                    help="全局梯度裁剪阈值。2026-11-26 新增：实测 gnorm P50=2.11/P90=6.20，"
                         "固定 1.0 时每个 batch 都被缩放 2–6 倍，与 Adafactor 的 "
                         "α=max(eps2,RMS(θ)) 叠加后 patchify 每步只剩 0.29 个 bf16 量子"
                         "（旧 2^-8 估法；按真实 2^-7 量子换算是 0.19）"
                         "默认 1.0 保持旧行为；调到 2.5≈P90 可让主干真实步长抬到 ~0.7 量子。")
    # bf16 随机舍入 + 选择性 fp32 master（2026-11-26 新增；默认全关）
    ap.add_argument("--sr-master-budget-m", type=float, default=0.0,
                    help="随机舍入+fp32 master 的参数预算（百万）。0=关闭（逐位等于旧行为）。"
                         "每 1M 参数多占 4MB 显存：peak 16.4GB 时可开到约 600M（+2.4GB）。"
                         "选中张量的更新在 fp32 累加、按 SR 写回 bf16，绕开 0.29 量子/步的截断。")
    ap.add_argument("--sr-master-prefixes", nargs="*", default=[],
                    help="按前缀优先选择张量（先匹配先占预算）。默认顺序 "
                         "dec_blocks. → patchify. → full_head. → skips. → bottleneck.")
    # 2026-11-26: SR 显式开关组（全部默认 OFF；不传 = 现有训练行为零变化）
    ap.add_argument("--sr-master", action=argparse.BooleanOptionalAction, default=False,
                    help="开启 bf16 随机舍入 + 选择性 fp32 master。默认关闭；"
                         "开启时必须搭配 --reset-optim（旧动量与 fp32 master 参数源会错位）。")
    ap.add_argument("--sr-modules", default="",
                    help="逗号分隔的模块名前缀/正则（正则写 re:^dec_blocks\\.0\\.）；"
                         "空=按内置默认顺序选全合适模块。仅在 --sr-master 开启时生效。")
    ap.add_argument("--sr-dtype", choices=["bf16"], default="bf16",
                    help="master 写回的前向参数 dtype；当前仅支持 bf16（预留位）。")
    ap.add_argument("--sr-every", type=int, default=1,
                    help="每 N 个 optimizer.step 把 fp32 master SR 写回 bf16 一次；1=每步（旧行为）。")
    ap.add_argument("--sr-include-dim1", action=argparse.BooleanOptionalAction, default=True,
                    help="SR 是否纳入 dim<=1 的 scale/bias/向量类参数（如 "
                         "full_head.pre_proj_scale）。默认 on；关闭则这类小 scale 仍原位 bf16。"
                         "注：sakiko promote_gate_params_fp32 跳过 dim=1，bf16_sr 旧 exclude 也"
                         "曾排除 pre_proj_scale，双重点排除。")
    ap.add_argument("--adamw8bit-gate", action="store_true",
                    help="opt_gate 改用 bitsandbytes AdamW8bit（>=4096 元素张量状态为 uint8）。"
                         "仅续训（有 --resume）时必须搭配 --reset-optim；真从头/warmstart "
                         "优化器本就新建，无需该参数。small tensors(<4096) 仍按 "
                         "bitsandbytes 设计用 fp32。")
    ap.add_argument("--data-gate-report-dir", default="",
                    help="ds1 每批采样统计落盘目录（σ 分桶/质量分/来源分布，jsonl + 每 50 批 rollup）。"
                         "空=关闭。既有 --data-gate-report 仍是 ds2 门禁 JSON 输入，二者不冲突。")
    ap.add_argument("--probe-qlog", default="",
                    help="可选：把每步参数位移 q/step、master-bf16 差、峰值显存、步耗时写入该目录 jsonl。"
                         "空=关闭（默认），不影响训练行为。")
    # 每素材最多 N 遍（硬规矩，2026-11-26 用户指定）
    ap.add_argument("--max-sample-passes", type=int, default=2,
                    help="每条素材最多参与训练几遍。默认 2（硬上限）：用 PassLimitedSampler "
                         "发牌，达到上限的样本永久退出采样池；池子耗尽即 SystemExit，"
                         "绝不回绕复用。0=关闭门禁（旧行为，不建议）。")
    ap.add_argument("--usage-ledger", default="outputs/sample_usage_ledger.json",
                    help="遍数计数账本（JSON）。ds2 用此路径；ds1/ds3/ds4 各自用 "
                         "outputs/sample_usage_ledger_<key>.json。启动读入、每 50 个样本与退出时落盘。")
    ap.add_argument("--ds1-ledger", default="",
                    help="ds1 自监督账本路径覆盖。空=用默认 outputs/sample_usage_ledger_ds1.json；"
                         "给新路径即可从头一遍（每条重新满 2 遍），不碰历史账本。")
    ap.add_argument("--group-manifest", default="",
                    help="场景×σ带分组清单（outputs/group_manifest_20261128/groups.json）。"
                         "非空时 ds2 改由 GroupRoundRobinScheduler 发牌：组间轮转+"
                         "可选 --scene-quota 显式配额，禁止跨组混池，仍受 max_sample_passes 硬上限。")
    ap.add_argument("--group-usage-ledger", default="",
                    help="分组调度器专用账本；空=outputs/group_manifest_20261128/usage_ledger_group.json。"
                         "与 --usage-ledger 分开，避免两套发牌器互相污染遍数。")
    ap.add_argument("--scene-quota", default="",
                    help="显式场景配额，如 m0_b0:0.3,m0_b1:0.2,m1_b0:0.5；"
                         "只在 --group-manifest 非空时生效。空=纯组间轮转。")
    ap.add_argument("--assume-history-passes", type=int, default=1,
                    help="ds1/ds3/ds4 没有历史账本时，按该值保守预置已用遍数（默认 1，"
                         "即每条只再允许 1 遍）。0=视为从未训练（仅在确认历史未用时可设）。")
    ap.add_argument("--channel-std-loss", type=float, default=0.0,
                    help="逐通道 std 匹配损失权重：只罚 pred 通道 std 低于 target 的部分")
    ap.add_argument("--channel-std-target", type=float, default=0.85,
                    help="逐通道 std 达到 target 的该比例才不罚（默认0.85）")
    ap.add_argument("--psd-loss", type=float, default=0.0,
                    help="径向频带功率占比匹配损失权重（低频/中频/高频各带同权）")
    ap.add_argument("--local-contrast-loss", type=float, default=0.0,
                    help="patch 局部对比损失权重：匹配相邻 2x2 patch 均值的差分幅值，"
                         "把 32px 块间对比拉回干净 latent；0=关闭")
    ap.add_argument("--spectrum-loss", type=float, default=0.0,
                    help="频谱形状损失权重：匹配 0.25-0.5 高频能量占比 + 径向斜率；0=关闭")
    ap.add_argument("--temporal-loss", type=float, default=0.0,
                    help="时间差分损失权重：匹配 x0hat 相邻帧差与干净 x0 的帧差；0=关闭")
    ap.add_argument("--temporal-mode", choices=("legacy", "mdm"), default="mdm",
                    help="时序损失形式：mdm=方向-幅值解耦+运动/静止分离+细节保护(MDM-TL，"
                         "2026-12-07 起默认，修复『mdm 实现但永不调用』)；"
                         "legacy=旧帧差L1（易过平滑，回滚用）")
    ap.add_argument("--mdm-lambda-dir", type=float, default=1.0,
                    help="MDM 方向约束权重 λd")
    ap.add_argument("--mdm-lambda-mag", type=float, default=1.0,
                    help="MDM 幅值约束权重 λm")
    ap.add_argument("--mdm-tau0", type=float, default=1.0,
                    help="MDM 运动置信度下限 τ0（真值帧差 L2 范数；b2实测P10≈1.08）")
    ap.add_argument("--mdm-tau1", type=float, default=2.5,
                    help="MDM 运动置信度上限 τ1（真值帧差 L2 范数；b2实测P50≈2.22）")
    ap.add_argument("--mdm-w-motion", type=float, default=1.0,
                    help="MDM 运动区损失权重")
    ap.add_argument("--mdm-w-static", type=float, default=0.5,
                    help="MDM 静止区稳定性权重")
    ap.add_argument("--mdm-w-detail", type=float, default=0.0,
                    help="MDM 细节保护权重上限（0=关闭；按 (1-σ)^p 缩放）")
    ap.add_argument("--mdm-detail-sigma-pow", type=float, default=1.0,
                    help="MDM 细节保护随噪声衰减指数 p")
    ap.add_argument("--prune", action="store_true", help="显式开启才自动删除旧 checkpoint")
    ap.add_argument("--keep-recent", type=int, default=2)
    ap.add_argument("--sample-cmd", default="", help="阶段末/指定步执行的采样命令（可空）")
    ap.add_argument("--sample-at", default="",
                    help="逗号分隔的采样步（如 100,200）；与 --sample-cmd 配合，非阶段末也可采样")
    ap.add_argument("--ds1", default="latents_new")
    ap.add_argument("--ds1-extra", default="", help="额外 ds1 目录（高帧数 latent），与 ds1 合并")
    ap.add_argument("--extra-ratio", default="1:2", help="ds1:extra 混采比例，如 1:3")
    ap.add_argument("--sample-balance", choices=["ratio", "source"], default="ratio",
                    help="ratio=按文件比例混采（旧行为）；source=按源视频配平，"
                         "避免 9f/13f 重叠源被双喂、13f 独有源饿死")
    ap.add_argument("--source-nine-slots", type=int, default=3,
                    help="source 采样器每个重叠源每轮的 9f 槽数（默认3，总槽4）")
    ap.add_argument("--resume-sample-cursor", type=int, default=-1,
                    help="resume 时全局样本游标；-1=优先后 ckpt 内 train_state，"
                         "再回退 (start_step-1)*accum；跨旧 ckpt 建议显式指定")
    ap.add_argument("--resume-state", default="",
                    help="旧 ckpt 没有 train_state 时，从该 JSON 恢复 "
                         "sample_cursor/running/best_loss/n_done/zero_running")
    ap.add_argument("--shuffle-seed", type=int, default=0, help=">0 启用固定种子 shuffle")
    ap.add_argument("--seed", type=int, default=0,
                    help=">0 时固定 torch/cuda/python RNG，供 A/B 对齐噪声采样")
    ap.add_argument("--reseed-before-loop", type=int, default=0, choices=(0, 1),
                    help="训练循环起点重新播种（配合 --seed>0）。默认 0=沿用历史行为。"
                         "受控 A/B 必须开：否则模型初始化消费的 RNG 不同，"
                         "两条臂第一步的噪声 ε 与 σ 就不同，loss 不可比。")
    ap.add_argument("--holdout", type=float, default=0.0, help="ds1 按源视频哈希留出的比例（0~0.2）")
    ap.add_argument("--p1-until", type=int, default=4000, help="P1 自监督延长到该步（默认 4000）")
    ap.add_argument("--p2-until", type=int, default=7000, help="P2 纯蒸馏窗口终点（默认 7000；延长可继续纯教师蒸馏而不切入 P3）")
    ap.add_argument("--ds2", default="", help="离线教师目标 .pt 目录（含 v_teacher）")
    ap.add_argument("--ds3", default="", help="高质量通用 latent 目录")
    ap.add_argument("--ds4", default="", help="二次元专项 latent 目录")
    # ---- 4000 步换装（本地直推理教师，不依赖 ComfyUI 服务）----
    ap.add_argument("--p2-autogen", action="store_true",
                    help=f"step{SWAP_STEP} 到点自动换装：暂停 -> 释放 DiT -> 教师直推理生成 DS2 "
                         f"缓存 -> 释放教师 -> 重载 DiT -> 自动接 P2 蒸馏")
    ap.add_argument("--p2-latent-dir", default="latents_new", help="教师输入 x0 的 latent 目录（DS2 样本）")
    ap.add_argument("--p2-prompts", default="teacher_prompts.json", help="latent 文件名 -> prompt 的配对表")
    ap.add_argument("--p2-out", default="teacher_targets", help="教师缓存输出目录（同时作为 ds2）")
    ap.add_argument("--p2-min", type=int, default=2000, help="缓存不足此条数则拒绝启动 P2")
    ap.add_argument("--p2-resigma", action="store_true",
                    help="P2 蒸馏时复用缓存 x0/noise，按 --t-sched/--t-sigma 重新加噪，"
                         "并用精确 target=noise-x0；用于补齐教师缓存缺失的低 σ 段")
    ap.add_argument("--p2-high-min-sigma", type=float, default=0.5,
                    help="--p2-resigma 与 --t-high-ratio>0 时，缓存 t≥该值才复用缓存 t/v_teacher；"
                         "否则用高 σ 重采样 + 精确 noise-x0")
    ap.add_argument("--data-gate-report", default="",
                    help="主机 data_gate.py 产生的分组 JSON；给了就按 kept 过滤并按组轮转采样，"
                         "不再直接 MixedFiles 混池")
    ap.add_argument("--data-gate-report-ds1", default="",
                    help="ds1 专用门禁 JSON（与 ds2 的 --data-gate-report 同构；给了就按 kept "
                         "过滤 ds1 并按组轮转采样，空=关闭）。报告由 data_gate.py 对 ds1 产出")
    ap.add_argument("--data-gate-strict", action="store_true",
                    help="data-gate 报告里 missing_or_underfilled 非空则直接拒绝启动")
    ap.add_argument("--self-renoise", action="store_true",
                    help="自再加噪训练：先用当前模型在 xt 上无梯度前向得到 x0_pred，"
                         "再把 x0_pred 加噪到 --sr-sigma-min/max 训练第二步。"
                         "用于修 teacher-forcing 的 exposure bias，成本约 2x 前向。")
    ap.add_argument("--sr-sigma-min", type=float, default=0.10,
                    help="self-renoise 第二步的 sigma 下限")
    ap.add_argument("--sr-sigma-max", type=float, default=0.50,
                    help="self-renoise 第二步的 sigma 上限")
    ap.add_argument("--rollout2", action="store_true",
                    help="轻量 2 步 rollout：sigma=1 无梯度前向生成 x0_pred，"
                         "再以 (1-t)*x0_pred+t*noise 到 sigma≈0.8，最后一步反传。"
                         "与 --self-renoise 互斥。")
    ap.add_argument("--rollout2-mid-sigma", type=float, default=0.80,
                    help="2 步 rollout 的中间 sigma；默认 0.8")
    ap.add_argument("--rollout2-low-consistency", type=float, default=0.0,
                    help="2 步 rollout 的低频结构一致性权重；两项 x0 的 low band 归一 MSE。")
    ap.add_argument("--low-tv-loss", type=float, default=0.0,
                    help="低频分量总变差正则权重（1e-4~1e-3）；对 x0hat 的 low band "
                         "计算相邻像素差 L1，抑制低频被摊平成纯色块。")
    ap.add_argument("--band-cond", action="store_true",
                    help="A1：把 xt 的 low/mid/high 占比经零初始化 band_mlp 加到共享 cond。"
                         "只做一次 rfft2，不做 30 个 Block 逐块 FFT。")
    # ---- 2026-12-02 SRF / MSP（默认开，对应《思考了 51s》第一、第二优先级）----
    ap.add_argument("--srf", type=int, default=1, choices=(0, 1),
                    help="SRF 语义表征反馈：中间层摘要回注现有条件通道。"
                         "1=开（默认），0=A 组消融基线。step0 逐 bit 恒等。")
    ap.add_argument("--msp", type=int, default=1, choices=(0, 1),
                    help="MSP 迭代掩码语义规划：把 16 语义槽从输出端移到双链中段。"
                         "1=开（默认），0=B 组对照（仅旧 dual_sem 输出端语义）。")
    ap.add_argument("--msp-inject", type=float, default=1.0,
                    help="MSP 注入强度。0=C 组（主干可绕过语义条件），"
                         "1=D 组（强制注入）。C vs D 用于区分收益来自参数还是语义控制。")
    ap.add_argument("--msp-aux-weight", type=float, default=0.02,
                    help="MSP 掩码建模辅助 loss 权重；0=不加，仅靠主 flow loss 训规划器。")
    # ---- 2026-12-02 GSP-X v0：全局计划/世界状态控制层（默认开）----
    ap.add_argument("--gspx", type=int, default=1, choices=(0, 1),
                    help="开启 GSP-X 全局规划控制层；高 sigma 优先 Structure，低 sigma 放开 Rendering。")
    ap.add_argument("--gspx-sem", type=int, default=256,
                    help="GSP-X 紧凑计划宽度，默认 256。")
    ap.add_argument("--gspx-rank", type=int, default=64,
                    help="GSP-X 双链注入低秩宽度，默认 64。")
    ap.add_argument("--gspx-aux-weight", type=float, default=0.02,
                    help="GSP-X 计划对齐辅助损失权重，默认 0.02。")
    # ---- 2026-12-02 HAFB / FSDTCWPT / FusedLNGRN / HGMFused（默认开）----
    # 之前这四个开关只有 sakiko 里的 cfg 默认值，没有 CLI 入口，导致「新设计 vs 旧设计」
    # 无法做受控 A/B（只能改源代码）。这里补上，默认值 = 当前默认行为，现有流程零变化。
    ap.add_argument("--hafb", type=int, default=1, choices=(0, 1),
                    help="HAFB-HG 高阶门控自适应特征块（R 链 FFN 后残差出口）。"
                         "1=开（默认），0=关闭（旧设计对照臂）。")
    ap.add_argument("--fsdtcwpt", type=int, default=1, choices=(0, 1),
                    help="FSDTCWPT 双树实能量小波包统计（9 维条件，零参数）。"
                         "1=开（默认），0=关闭。关掉后 HAFB 条件维度会少 9。")
    ap.add_argument("--fused-ln-grn", type=int, default=1, choices=(0, 1),
                    help="R 链 LayerNorm 换成 FusedLNGRN（同算子 + 零初始化 GRN 分支）。"
                         "1=开（默认，与 nn.LayerNorm 逐 bit 等价），0=退回 nn.LayerNorm。")
    ap.add_argument("--hgm-replace-ffn", type=int, default=1, choices=(0, 1),
                    help="R 链 FFN 换成 HGMFused（HGConvGLU 严格子类 + 零初始化 mix 分支）。"
                         "1=开（默认，旧键逐键落位），0=退回裸 HGConvGLU。")
    ap.add_argument("--hgm-mix-rank-ratio", type=float, default=0.0625,
                    help="HGMFused mix 分支低秩比例（rank=dim*ratio，下限 16）。默认 0.0625。")
    ap.add_argument("--dyt-rendering", type=int, default=0, choices=(0, 1),
                    help="DyT 替代 R 链 LayerNorm。**默认 0**：tanh 会饱和，与 LayerNorm"
                         "不数值等价，需要 calibrate_from_layernorm + 独立 A/B。")
    ap.add_argument("--band-heads", action="store_true",
                    help="A3：启用 low/mid/high 三个零残差 denoise 头，并冻结旧 final_proj。"
                         "三头以 depthwise 恒等 + 1x1 零初始化起步，step0 与基线逐 bit 一致。")
    ap.add_argument("--band-high", action="store_true",
                    help="A3：启用 high 头。默认关闭并冻结 high 头参数，"
                         "防止主 x0 loss 绕过 v_band_w_high=0 把 high 头训起来。")
    # ---- 2026-11-26 融合管线新开关（默认全关；关闭路径与基线逐位等价）----
    ap.add_argument("--freq-route", action="store_true",
                    help="FreqFormer 轻量频域路由（默认关）。低秩三频带注意力门控，"
                         "state_dict 前缀 freqrouter.；cfg 透传 freq_route*。")
    ap.add_argument("--freq-route-rank", type=int, default=8,
                    help="FreqRouter 低秩瓶颈秩，默认 8（契约 §2）。")
    ap.add_argument("--freq-route-scale", type=float, default=1.0,
                    help="FreqRouter 门控幅度系数 gates=1+scale·tanh(…)，默认 1.0。")
    ap.add_argument("--freq-route-topk", type=int, default=0,
                    help="高频 token Top-k 稀疏保留数；0=关闭。")
    # ---- 2026-11-27 v3：频域解耦稀疏瓶颈 ----
    ap.add_argument("--text-token-dir", default="",
                    help="128-token UMT5 文本 token 缓存目录（text_tokens_*.pt）；"
                         "只有 --text-cross-attn 真正需要。")
    ap.add_argument("--text-dropout", type=float, default=0.2,
                    help="CFG 训练期文本 token 丢弃率。2026-12-06 配方永久默认 0.2；"
                         "丢弃样本用 zero token + 全 True mask，绝不广播 -inf。")
    # ---- 2026-12-10 STIV 统一 T2V/TI2V/I2V（默认开；独立回滚） ----
    ap.add_argument("--stiv", action=argparse.BooleanOptionalAction, default=True,
                    help="默认开：同一主干按 T2V/TI2V/I2V 三任务训练，"
                         "I2V/TI2V 用干净首帧 latent 替换 + 首帧 loss mask。"
                         "--no-stiv 或 PYRAGATE_STIV=0 完整回滚旧单任务路径")
    ap.add_argument("--stiv-task-weights", default="50,40,10",
                    help="T2V,TI2V,I2V 任务配比（按有效训练步数，默认 50/40/10）")
    ap.add_argument("--stiv-image-dropout", type=float, default=0.05,
                    help="图像条件独立 dropout（仅 TI2V/I2V；命中退化为 T2V 语义）。"
                         "与 --text-dropout 正交，覆盖四种条件组合")
    ap.add_argument("--stiv-lr-scale", type=float, default=1.0,
                    help="P3 低 LR 受控微调系数：配合 --resume 从旧 ckpt 切入 STIV 时"
                         "设 0.1~0.3 做受控微调；默认 1.0 = 不改变现有 LR")
    # 2026-12-07 UMT5-XXL Enhanced：默认开；--no-semantic-token 回退 pooled-only。
    ap.add_argument("--semantic-token", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="默认开：从 text_emb 缓存读取 semantic_tokens 并进主干；"
                         "--no-semantic-token 回退旧单一 pooled 条件")
    ap.add_argument("--semantic-token-dim", type=int, default=512)
    ap.add_argument("--semantic-token-rank", type=int, default=256)
    ap.add_argument("--semantic-token-count", type=int, default=64)
    ap.add_argument("--semantic-token-layers", type=int, default=2)
    ap.add_argument("--semantic-token-heads", type=int, default=8)
    # 2026-12-08 梯度死锁修复：默认唤醒语义注入器（out_proj 小随机 + gate=0.1）。
    # 旧实现 gate=0 + out_proj/pool_proj 零初始化互相锁死梯度，训练 2202 步
    # 语义链输出恒为 0。resume 旧 ckpt 时检测到死锁态会就地唤醒并打印。
    # --no-semantic-token-wakeup 回滚旧死锁口径（仅 A/B 对照）。
    ap.add_argument("--semantic-token-wakeup", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="默认开：唤醒语义 token 链路（打破 gate/out_proj 零梯度死锁）；"
                         "--no-semantic-token-wakeup 回滚旧死锁行为")
    ap.add_argument("--semantic-token-gate-init", type=float, default=0.1,
                    help="唤醒后的 gate 初值（默认 0.1 小正值；0 会重新死锁）")
    # 2026-12-08 门控最低限制保护：所有门控都必须有非零下限，防被压回 0 饿死。
    ap.add_argument("--semantic-token-gate-floor", type=float, default=0.05,
                    help="语义 token 注入门控 tanh(gate) 的非零下限（默认 0.05）；"
                         "0=回滚旧行为（允许完全关闭，会重新死锁）")
    # 2026-12-08 零初始化死锁运行期哨兵：load 后扫描"proj 全零 + gate 全零"
    # 的死锁模块，发现即拒绝训练。默认开；--no-zero-init-guard 回滚（A/B 用）。
    ap.add_argument("--zero-init-guard", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="默认开：load 后检测 proj+gate 双零初始化死锁并拒绝训练；"
                         "--no-zero-init-guard 回滚")
    # 2026-12-08 死模块清理：默认删除四类确认永久死的旧模块（约 112M）。
    # 加此开关恢复构造，仅旧 ckpt 严格对照 / 回滚到旧输出头 / 无 dual 架构时用。
    ap.add_argument("--restore-dead-modules", action="store_true",
                    help="恢复构造四类死模块：旧 OutputHead 三件套 84.8M + "
                         "ref_proj 9.4M + sds_unify s/r_proj 11.8M + "
                         "VLM cross_injectors 6.3M（默认全不构造）")
    # 2026-12-08 L2：encoder 段 text-cross 三态开关（不传=按模型工厂默认）。
    # 此前 default=0 会无条件覆盖工厂值，等于把工厂"默认开"静默改成关。
    ap.add_argument("--text-cross-encoder-layers", type=int, default=None,
                    help="encoder 段挂 text cross-attn 的层数（4b5sds 工厂默认 8=stem 全挂）；"
                         "不传=按工厂；0=关掉 encoder 段（回滚）")
    ap.add_argument("--text-cross-encoder-start", type=int, default=None,
                    help="encoder 段起始块；不传=按工厂（0）")
    ap.add_argument("--text-cross-encoder-rank", type=int, default=None,
                    help="encoder text-cross Q/O 低秩；不传=按工厂（4b5sds 为 256），0=全秩")
    ap.add_argument("--text-cross-gate-floor", type=float, default=None,
                    help="门控最低限制保护：gate=clamp(base_gate*sigma, floor, 0.2)。"
                         "不传=按工厂（4b5sds 为 0.03）；0=允许被 σ 压到 0（旧行为）")
    ap.add_argument("--text-cross-zero-init-o", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="出口投影零初始化 → 接入瞬间严格恒等；不传=按工厂（4b5sds 开）")
    # 2026-12-08 结构化字段槽：解析出的字段作为独立条件槽，不再摊平再平均。
    ap.add_argument("--structured-field-cond", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="默认开：把 ENTITY/APPEARANCE/SPATIAL/ACTION/ORIGINAL_PROMPT "
                         "各自作为独立条件槽拼进 text_cross 的 K/V 序列；"
                         "--no-structured-field-cond 回滚为只喂摊平文本 token")
    ap.add_argument("--text-field-dir", default="",
                    help="结构化字段槽缓存目录（tools/build_structured_field_tokens.py 产出）；"
                         "开启字段槽时必填，缺文件 fail-fast 不静默旁路")
    ap.add_argument("--structured-field-count", type=int, default=None,
                    help="字段槽数量；不传=按工厂（5）")
    ap.add_argument("--structured-field-dim", type=int, default=None,
                    help="字段槽维度；不传=按工厂（3072，与 text_cross_text_dim 一致）")
    ap.add_argument("--adaln-text-all", action=argparse.BooleanOptionalAction,
                    default=None, help="30 层全挂低秩 AdaLN 文本调制")
    ap.add_argument("--adaln-text-rank", type=int, default=0,
                    help="全层 AdaLN 低秩；0=全秩，128=预算版")
    ap.add_argument("--sigma-adapter", action=argparse.BooleanOptionalAction,
                    default=None, help="σ 连续滑动低秩 adapter（30 blocks）")
    ap.add_argument("--sigma-adapter-rank", type=int, default=64)
    ap.add_argument("--context-tokens", action=argparse.BooleanOptionalAction,
                    default=None, help="4 个 pyramid tier context/register token")
    ap.add_argument("--context-token-rank", type=int, default=128)
    ap.add_argument("--repa-weight", type=float, default=0.05,
                    help="REPA DINOv2 特征对齐权重；0=关。默认 0.05（0.05–0.1 区间）")
    ap.add_argument("--syntax-aux-weight", type=float, default=0.02,
                    help="SyntaxCompiler aux loss 权重；0=关。保留主干 detach，"
                         "只回传 skip/ffn/cross/tier 四头 + gate/intent")
    ap.add_argument("--repa-cache-dir", default="",
                    help="每样本 DINOv2 特征 .pt 缓存目录；REPA 开启时必填")
    ap.add_argument("--repa-unfreeze-step", type=int, default=0,
                    help="repa_proj 阶段2 解冻步号：step<该步号阶段1冻结，0=从起点可训")
    ap.add_argument("--legacy-repa-proj", action="store_true",
                    help="2026-12-08：默认不再构造 repa_proj（iSARA 模式死权重，省 1.18M 参数）。"
                         "加此开关恢复构造，仅复现 legacy REPA loss 分支或旧 ckpt 对照时用")
    ap.add_argument("--repa-warmup", type=int, default=100)
    ap.add_argument("--repa-decay", type=int, default=50)
    ap.add_argument("--isara-mode", choices=["legacy", "isara"], default="isara",
                    help="legacy=原 REPA 1-cos；isara=iREPA conv 投影 + 教师空间 "
                         "z-score + SARA-lite 文本路由 TRD。2026-12-06 起默认 isara（含 "
                         "SARA-lite）；--isara-mode legacy 回退旧行为")
    ap.add_argument("--isara-trd-weight", type=float, default=1.0,
                    help="iSARA 模式下 TRD 项在 repa_weight 内的相对权重")
    ap.add_argument("--text-cross-attn", action=argparse.BooleanOptionalAction,
                    default=None, help="bottleneck 6 层文本 cross-attn（三态："
                    "不传=按模型工厂；4b5v3 默认开）")
    ap.add_argument("--text-cross-rank", type=int, default=0,
                    help="cross-attn Q/O 低秩秩；0=全秩，64/128=BandLR 式低秩")
    ap.add_argument("--text-cross-base-gate", type=float, default=None,
                    help="gate=base_gate*sigma；不传=按工厂（4b5sds 为 0.15）")
    ap.add_argument("--text-cross-text-dim", type=int, default=3072,
                    help="文本 token 宽度；官方 text_embedder 投影后为 3072")
    ap.add_argument("--text-cross-freeze-kv",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="冻结 cross-attn K/V（默认 True，保住官方文本先验）")
    ap.add_argument("--text-cross-init-wan", default=None,
                    help="官方 Wan2.2 5B diffusers 目录；给定则从 "
                         "blocks.12..17.attn2 1:1 初始化")
    ap.add_argument("--text-cross-decoder-layers", type=int, default=0,
                    help="把 text cross-attn 扩到最靠近 bottleneck 的 N 个 decoder "
                         "block（dec_blocks[:N]，对应官方 29,28,...）；0=只保留 6 层 "
                         "bottleneck。每层 +37.75M 全秩参数。")
    ap.add_argument("--text-cross-scale-alpha", type=float, default=0.0,
                    help="噪声感知文本缩放：text_tokens*(1+alpha*sigma)，0=关")
    ap.add_argument("--adaln-text-layers", default="",
                    help="逗号分隔 decoder block 索引（如 0,1,2）；并行 AdaLN-Zero "
                         "文本注入，零初始化恒等起步")
    ap.add_argument("--adaln-text-gate-hidden", type=int, default=256,
                    help="AdaLN-Zero sigma 门控 MLP 隐层宽度")
    ap.add_argument("--flow-consist-weight", type=float, default=0.0,
                    help="高σ流向一致性正则权重；第二遍低σ前向用 no_grad")
    ap.add_argument("--flow-consist-sigma-threshold", type=float, default=0.8,
                    help="仅当 batch 平均 σ≥该值时启用一致性正则")
    ap.add_argument("--flow-consist-ratio", type=float, default=0.95,
                    help="低σ分支 sigma=sigma*ratio")
    ap.add_argument("--flow-consist-every", type=int, default=8,
                    help="每 N 个 optimizer step 做一次一致性前向（第二前向 no-grad）。"
                         "2026-12-09 默认 2→8 降频提速（实测第二前向是主要耗时）；回滚传 2")
    # 2026-12-07 联合损失：主 loss(v-MSE) + 频域项(--x0-fourier-loss)，
    # 再加独立第三项低噪 x0-space 低通 cosine。
    # 注意：L_v 就是现有 v-MSE 主 loss，不另设 v 空间 cosine（曾误实现已删除）。
    # 默认开启；--no-x0-lowpass-cos 或环境 0 可回滚。
    ap.add_argument("--x0-lowpass-cos", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="低噪区 x0-space 空间低通 cosine；--no-x0-lowpass-cos 回滚")
    # 2026-12-07 用户亲订：0.15 → 0.30（低噪结构方向监督加倍）。
    # 回滚：显式 --x0-lowpass-cos-weight 0.15，或 --no-x0-lowpass-cos / PYRAGATE_X0_LP_COS=0。
    ap.add_argument("--x0-lowpass-cos-weight", type=float, default=0.30,
                    help="低噪 x0-space 低通 cosine 权重（默认 0.30；显式传 0.15 回到旧配方）")
    ap.add_argument("--x0-lowpass-sigma-max", type=float, default=0.4,
                    help="仅当 batch 平均 σ≤该值启用低噪 x0 cosine（高噪 x0hat 不准）")
    ap.add_argument("--x0-lowpass-kernel", type=int, default=8,
                    help="空间低通平均池化核（z-image-turbo 经验 k=8，避开高频头）")
    # 2026-12-02 双先验（方案 B）：默认关闭。开启时按整微批分派 full/partial/uncond，
    # partial 只保留池化文本（复用 CompiledScene 缓存指针，不带场景/token/几何）。
    ap.add_argument("--dual-prior", action="store_true",
                    help="启用双先验任务分派（需同时禁用未隔离条件支路）")
    ap.add_argument("--dual-prior-seed", type=int, default=20261202,
                    help="TaskSampler 固定种子；不消耗训练 RNG")
    ap.add_argument("--dual-prior-weights", type=int, nargs=3, default=(2, 1, 1),
                    metavar=("FULL", "PARTIAL", "UNCOND"),
                    help="full/partial/uncond 微批权重")
    ap.add_argument("--partial-sidecar", default="",
                    help="partial 侧车 jsonl 路径；partial 任务按 sample_id 读取池化文本指针")
    # 2026-12-03 v3.1 全模块：这些字段原先只在 UViT3DConfig 里，训练 CLI 没有入口，
    # 导致 --arch new 也只能开 HAFB/FSDTCWPT/FusedLNGRN/HGMFused，开不到下面六项。
    ap.add_argument("--plan-cond", action="store_true",
                    help="启用 SemanticWorldPlan 节点/边投影（plan_cond_enabled）")
    ap.add_argument("--nasr", action=argparse.BooleanOptionalAction, default=True,
                    help="启用 NASR 路由（out_gate 零初始化）；--no-nasr 关闭")
    ap.add_argument("--spb", action=argparse.BooleanOptionalAction, default=True,
                    help="启用 SPB 结构先验桥（无 spb_targets 时只有对齐损失）；--no-spb 关闭")
    ap.add_argument("--spb-aux-weight", type=float, default=0.0,
                    help="SPB 对齐辅助 loss 权重；0=不加，仅靠主干 flow loss 训桥接。"
                         "需配合 spb_targets 来源才有监督项")
    ap.add_argument("--spb-gate-init", type=float, default=0.15,
                    help="SPB 输出门初值（tanh 前）；0=旧版严格恒等死锁口径")
    # ---- S 分支存活损失（viability，2026-12-05）----
    # 只防 S 分支再次饿死，不决定生成目标；不做 S/R 梯度均衡，也不直接罚激活差。
    # 常数从健康档实测分布校准：rho_min≈0.05 / rho_max≈0.25 / g_target≈0.10。
    ap.add_argument("--viability-weight", type=float, default=0.0,
                    help="S 分支存活（贡献比软上下界）损失权重 λv；0=关闭。"
                         "B 档实验建议 0.05 起步；主约束是分支贡献，不是门参数。")
    ap.add_argument("--viability-rho-min", type=float, default=0.05,
                    help="健康档实测 rho_s 下沿；低于此值软惩罚（对数平方），防饿死。")
    ap.add_argument("--viability-rho-max", type=float, default=0.25,
                    help="健康档实测 rho_s 上沿留余量；高于此值软惩罚，防过度使用 S。")
    ap.add_argument("--gate-stab-weight", type=float, default=0.0,
                    help="unify 上采样门稳定项权重 λg；0=关闭。只阻止门重回近零，"
                         "不要求门保持初值；C 档实验建议 0.01 起步。")
    ap.add_argument("--gate-stab-target", type=float, default=0.10,
                    help="门系数安全目标（系数空间，非 raw gate）；高于 gate_floor=0.05，"
                         "低于早期健康档 0.15~0.25。")
    ap.add_argument("--viability-aux-ratio", type=float, default=1.0,
                    help="辅助损失相对主损失的允许比例；超过则本步按比例下调 λv/λg，"
                         "并打告警，避免辅助项主导生成目标。")
    # ---- AHT-SDS-X 异步异构时钟（L1 脚手架，默认关）----
    ap.add_argument("--aht", action="store_true",
                    help="启用 AHT 异步异构时钟：双链/四单元各自噪声条件；不改 I/O 与流匹配目标")
    ap.add_argument("--aht-delta", type=float, default=0.30,
                    help="Structure-Rendering 噪声间隔（0~1）；0=四时钟退化为同一 σ")
    ap.add_argument("--aht-clocks", choices=("dual", "four"), default="four",
                    help="时钟粒度：dual=S/R 两档；four=Structure/Coarse/Fine/Temporal 四档")
    ap.add_argument("--sds-hwm-direct", action=argparse.BooleanOptionalAction, default=True,
                    help="SDS 世界状态绕过 ASTSceneInject 池化直连；--no-sds-hwm-direct 关闭")
    # #52-C/D S-Path 残差旁路（默认关；仅独立实验 ckpt 开启，不污染基线）。
    ap.add_argument("--sds-bypass", action=argparse.BooleanOptionalAction, default=False,
                    help="跨链 comm 旁挂轻量 S 侧残差通道；--no-sds-bypass 关闭")
    ap.add_argument("--sds-bypass-alpha0", type=float, default=0.10,
                    help="旁路融合系数初值（小非零；0.05/0.10/0.20 三档独立实验）")
    ap.add_argument("--sds-bypass-alpha-max", type=float, default=0.5,
                    help="旁路融合系数上界，不可无限放大")
    ap.add_argument("--sds-bypass-bottleneck", type=int, default=0,
                    help="旁路瓶颈秩；0 回退 comm_rank")
    ap.add_argument("--sds-bypass-use-norm", action=argparse.BooleanOptionalAction, default=True,
                    help="旁路独立 LayerNorm；--no-sds-bypass-use-norm 关闭（C 档对照）")
    # 2026-12-06 SDS-X / USCC（默认开启；--no-sdsx / --no-uscc 显式回滚）
    ap.add_argument("--sdsx", action=argparse.BooleanOptionalAction, default=True,
                    help="SDS-X SCF 事件驱动通信（默认开）；--no-sdsx 回退旧低秩通信")
    ap.add_argument("--uscc", action=argparse.BooleanOptionalAction, default=True,
                    help="USCC 统一控制编译器（默认开）；--no-uscc 只留 SCF 中性计划")
    ap.add_argument("--uscc-trainable", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="放开 USCC 的 updater/transition 训练（默认冻结：训练期无 AST "
                         "输入，放开会产生永不学的孤儿梯度）；需 causal 监督数据")
    ap.add_argument("--uscc-ast-from-prompt", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="训练期从文本缓存 caption 构造 SceneAST 透传 USCC（默认关；"
                         "开启后 USCC 由 neutral 切 uscc 分支，会改 SCF budget/gain）；"
                         "--no-uscc-ast-from-prompt 回退纯中性计划。uscc_trainable 仍冻结")
    ap.add_argument("--pull", action=argparse.BooleanOptionalAction, default=False,
                    help="SCF 可微 soft-pull 反向请求（默认关；请求投影零初始化，"
                         "首步等权等价纯 Push）；--no-pull 关闭")
    ap.add_argument("--sdsx-packet-slots", type=int, default=8,
                    help="每类信息包槽位数 K")
    ap.add_argument("--sdsx-packet-rank", type=int, default=256,
                    help="信息包低秩宽度；默认 256 = 旧 comm_rank，便于 ckpt 迁移")
    ap.add_argument("--sdsx-event-threshold", type=float, default=0.35,
                    help="事件路由阈值；低于此值进入公平调度等待队列")
    ap.add_argument("--sdsx-min-budget", type=float, default=0.15,
                    help="单方向保底通信预算（反饥饿）")
    ap.add_argument("--sdsx-max-budget", type=float, default=0.60,
                    help="单方向通信预算上界")
    ap.add_argument("--sdsx-dual-prediction", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="S/R 独立预测 + 联合校正（默认开）；--no-sdsx-dual-prediction 回退旧融合")
    ap.add_argument("--ast-scene-inject", action=argparse.BooleanOptionalAction, default=True,
                    help="AST CompiledScene slots -> 主干条件（零门控恒等起步）；--no-ast-scene-inject 关闭")
    ap.add_argument("--sr-shared-proj", action="store_true",
                    help="共享 trunk + S/R 双出口投影（出口零初始化）")
    ap.add_argument("--sr-cond-mode", choices=("legacy", "split"), default="legacy",
                    help="S/R 条件模式；split 才启用分离条件")
    ap.add_argument("--sr-cond-s-off", default="",
                    help="split 模式下 S 链关闭的条件类，逗号分隔；合法值 text/plan/state/event/geometry/pooled")
    ap.add_argument("--sr-cond-r-off", default="",
                    help="split 模式下 R 链关闭的条件类，逗号分隔；合法值同上。"
                         "S/R 必须不同，否则 sr_condition_config 会拒绝（identical chains are legacy）")
    ap.add_argument("--multi-scale-align-weight", type=float, default=0.0,
                    help="多尺度文本特征对齐总权重；0=关")
    ap.add_argument("--align-w-shallow", type=float, default=0.05)
    ap.add_argument("--align-w-middle", type=float, default=0.03)
    ap.add_argument("--align-w-deep", type=float, default=0.01)
    ap.add_argument("--bottleneck-global-mlp",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="bottleneck 全局池化 MLP（零初始化恒等）")
    ap.add_argument("--bottleneck-global-rank", type=int, default=128,
                    help="全局 MLP 低秩瓶颈，默认 128（6 块约 4.7M 参数）")
    ap.add_argument("--band-lr-rank", type=int, default=0,
                    help="全主干结构化低秩 rank；0=关。64/128 会把 4B 砍到 ~0.5B；"
                         "1536 约对应 30~40%% 参数下降。仅从零训练可开。")
    ap.add_argument("--band-lr-scope", choices=["all", "attn", "ffn"], default="all",
                    help="低秩替换范围：all=qkv/o+w12/w3；attn=qkv/o；ffn=w12/w3")
    ap.add_argument("--band-lr-rank-enc", type=int, default=0,
                    help="encoder 段独立 rank；0=沿用 --band-lr-rank")
    ap.add_argument("--band-lr-rank-bottleneck", type=int, default=0,
                    help="bottleneck 段独立 rank；0=沿用 --band-lr-rank")
    ap.add_argument("--band-lr-rank-dec", type=int, default=0,
                    help="decoder 段独立 rank；0=沿用 --band-lr-rank")
    ap.add_argument("--band-lr-rank-attn", type=int, default=0,
                    help="注意力模块独立 rank；0=沿用段/全局 rank。"
                         "典型：1536 锚定稳定性，FFN 另压到 512。")
    ap.add_argument("--band-lr-rank-ffn", type=int, default=0,
                    help="FFN 模块独立 rank；0=沿用段/全局 rank。")
    ap.add_argument("--band-lr-rank-ffn-enc", type=int, default=0,
                    help="浅层 FFN 独立 rank；0=沿用 --band-lr-rank-ffn")
    ap.add_argument("--band-lr-rank-ffn-bottleneck", type=int, default=0,
                    help="bottleneck FFN 独立 rank；0=沿用 --band-lr-rank-ffn")
    ap.add_argument("--band-lr-rank-ffn-dec", type=int, default=0,
                    help="深层 FFN 独立 rank；0=沿用 --band-lr-rank-ffn")
    ap.add_argument("--band-lr-qk-rank", type=int, default=0,
                    help="Q/K 分开低秩 rank；0=Q/K 保持 dense（推荐先只压 V/O）。"
                         "注意 Q/K 低秩 1536 的参数量≈dense，不省参数。")
    ap.add_argument("--band-lr-vo-rank", type=int, default=0,
                    help="V 与 O 分开低秩 rank；0=V/O 保持 dense。"
                         "512 约省 0.378B（30 层 QKV+O 结构）。")
    ap.add_argument("--band-lr-attn-groups", type=int, default=0,
                    help="注意力分组块对角组数 G；0=关。G=2 约省 0.566B"
                         "（Q/K/V/O 各半，组内全秩、组间零交互）。")
    ap.add_argument("--band-lr-attn", action=argparse.BooleanOptionalAction,
                    default=True, help="是否低秩替换 self-attn qkv/o")
    ap.add_argument("--band-lr-ffn", action=argparse.BooleanOptionalAction,
                    default=True, help="是否低秩替换 SwiGLU w12/w3")
    ap.add_argument("--attn-spatial-window", type=int, default=0,
                    help="spatial 头局部窗口边长；0=关。加性 mask，"
                         "不承诺 ROCm 省 FLOPs，只作质量消融")
    ap.add_argument("--hybrid-loss", action="store_true",
                    help="高 σ 偏 v-loss、低 σ 偏 x0-loss 的逐样本混合；"
                         "不是双头参数化，仍是单 x0 输出")
    ap.add_argument("--x0-sigma-power", type=float, default=1.0,
                    help="x0/x0hp 的 σ 权重指数；1=现有 σ，2=σ²；"
                         "仅作消融，direct x0 下没有 1/σ 抵消问题")
    ap.add_argument("--fourier-sigma-weight", action="store_true",
                    help="频域解耦损失：低频 ∝σ²，中/高 ∝(1-σ)²")
    ap.add_argument("--band-head-lr", action="store_true",
                    help="多尺度低秩频带头（默认关）。挂在 full_head.bandlr 下，"
                         "前缀 bandlr.；关闭时前向不调用，与基线逐位等价。")
    ap.add_argument("--bandlr-structure-loss", type=float, default=0.0,
                    help="bandlr 低频共享特征 Sobel 结构正则权重；默认 0（只监控）。"
                         "启用时由 bandlr 的 structure_reg 直接进 loss。")
    ap.add_argument("--reset-bandlr-low-gate", action="store_true",
                    help="resume 后把 full_head.bandlr.low_gate_logit 强制重置为 "
                         "--bandlr-low-gate-init（旧 ckpt 是 -3.0，新代码默认 -8.0）")
    ap.add_argument("--bandlr-low-gate-init", type=float, default=-8.0,
                    help="新建/重置 low_gate_logit 的初始值；sigmoid(-8)=3.35e-4")
    ap.add_argument("--semantic-proj", action="store_true",
                    help="latent 语义投影头占位开关（默认关）。当前无离线 CLIP 帧级"
                         "特征缓存：挂载后冻结、不接损失；前缀 semproj.。")
    ap.add_argument("--latent-distill", action="store_true",
                    help="在线低秩中间层蒸馏占位开关（默认关）。无在线冻结教师挂载"
                         "时显式报错，禁止静默跑空 loss；前缀 ldistill.。")
    ap.add_argument("--v-band-loss", type=float, default=0.1,
                    help="A3 的 v 频带监督总权重；只在 --band-heads 时生效，0=关闭。"
                         "监督对象是 v_teacher=noise-x0 的 low/mid/high 残差，不是 x0。")
    ap.add_argument("--v-band-w-low", type=float, default=1.0)
    ap.add_argument("--v-band-w-mid", type=float, default=0.5)
    ap.add_argument("--v-band-w-high", type=float, default=0.2)
    ap.add_argument("--band-lr", type=float, default=1e-4,
                    help="A3 三个带头的独立 AdamW lr；零初始化 proj 需要逐元素归一化。")
    ap.add_argument("--band-cond-lr", type=float, default=1e-5,
                    help="A1 band_mlp 的独立 AdamW lr。实测 1e-4 一步会把 x0 从 0.104 "
                         "抬到 0.146，A1 必须比 A3 低一个量级。")
    ap.add_argument("--band-head-scale", type=float, default=0.05,
                    help="A3 三头的固定残差缩放。feat RMS≈62，1x1 头权重 7e-5 时"
                         "原始输出 RMS≈0.23；不缩放会 20 步把 v 改掉 1/3。")
    ap.add_argument("--allow-arch-change", action="store_true",
                    help="允许 resume 时模型新增参数（A1 band_mlp / A3 band_head_*）。"
                         "只跳过参数顺序 fatal，不改旧权重。")
    ap.add_argument("--share-special-ffn", action=argparse.BooleanOptionalAction, default=True,
                    help="4b5fs 专项块与 enc 末块是否共享 FFN。热启建议 --no-share-special-ffn，"
                         "两套 FFN 都保留；全新训练再开省 151M。仅 4b5fs 生效。")
    for _flag, _help in (
        ("a2-crossmodal", "4b5fs 跨模态模块（默认按 full_stack 开）"),
        ("a2-crossmodal-in-attn", "4b5fs 摘要 K/V 拼进每层注意力（bias-SDPA 慢路径的开关）"),
        ("dual-branch-adaln", "4b5fs 双支 AdaLN"),
        ("dual-sem-head", "4b5fs 语义边界双功能头"),
        ("snr-cond", "4b5fs SNR 条件调制"),
        ("local-conv", "4b5fs 每块局部卷积"),
        ("pau-syntax", "4b5fs PAU 语法平面"),
    ):
        ap.add_argument(f"--{_flag}", action=argparse.BooleanOptionalAction, default=None,
                        help=_help + "（三态：不传=按 full_stack 默认）")
    ap.add_argument("--dual-sem-ffn-hidden", type=int, default=None,
                    help="4b5fs 语义边界头的 SwiGLU 宽度（full_stack 默认 3484）。"
                         "每步耗时主要来自它：3484→1024 约省 1.6s/步。")
    ap.add_argument("--reset-optim", action="store_true",
                    help="resume 时丢弃旧 optimizer_state，新架构从零动量开始。"
                         "新增参数会改变 param group 布局，旧二阶矩无法安全映射。")
    ap.add_argument("--partition-init", action="store_true",
                    help="分区初始化：从 --resume ckpt 只继承 KEEP 分区权重，"
                         "FRESH 分区保持模型构造时的全新初始化值。强制丢弃 optimizer_state、"
                         "EMA 与样本进度，从 step1 开始。用于低噪声基础保留 + 高噪声重训。")
    ap.add_argument("--partition-policy", choices=["default", "stem-only", "all-fresh"],
                    default="default",
                    help="分区策略（仅 --partition-init 生效）："
                         "default=保留 stem/双链/FFN/三头；"
                         "stem-only=只保留 stem/FFN；all-fresh=全部分区全新初始化。")
    ap.add_argument("--p2-limit", type=int, default=0, help="0=全量生成；冒烟可设 5")
    ap.add_argument("--p2-cfg", type=float, default=6.0)
    ap.add_argument("--p2-min-free", type=float, default=MIN_FREE_GB_TEACHER,
                    help="载教师前要求的空闲显存（GB），低于此直接拒绝，不硬挤")
    # ===== 2026-11-29 高σ收敛强化（效果栈核心）=====
    ap.add_argument("--min-snr-gamma", type=float, default=5.0,
                    help="Min-SNR loss 加权 gamma。2026-12-06 配方永久默认 5.0；"
                         "按 SNR=((1-σ)/σ)² 对 x0 loss 逐样本加权，clip 到 gamma，"
                         "高σ梯度不再被淹没。显式设 0=关（会触发配方守卫）")
    # 2026-12-07 Soft-Min-SNR：w=min(SNR,γ)/SNR 在 snr=γ（σ≈0.309）处一阶导有 kink，
    # 换成平滑 w=γ/(snr+γ)，两端极限一致、全程可导。默认开；
    # --no-min-snr-soft 回滚到 clamp 硬版（行为逐位可复现）。
    ap.add_argument("--min-snr-soft", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Soft-Min-SNR：γ/(snr+γ) 平滑权重（默认开）；"
                         "--no-min-snr-soft 回滚 clamp(γ/snr,max=1) 硬版")
    # ===== 2026-12-09 Prediction-Loss Alignment + f-loss (arXiv:2609.02748) =====
    ap.add_argument("--v-w-enable", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="主 v-loss 加有界 w(t) 加权（默认开；UPFO 第三层缺口）。"
                         "v 参数化专用口径：w=clip(γ/(snr_v+γ),w_min,w_max)，"
                         "snr_v 不用 ε 参数化的 ((1-σ)/σ)²；--no-v-w-enable 回滚裸 MSE")
    ap.add_argument("--v-w-snr-pow", type=float, default=2.0,
                    help="v 参数化难度代理 snr_v=(1/σ)^pow（默认2；σ小→snr大→w小）")
    ap.add_argument("--v-w-min", type=float, default=0.25,
                    help="主 v-loss 权重下限（防低噪段被完全压死）")
    ap.add_argument("--v-w-max", type=float, default=1.0,
                    help="主 v-loss 权重上限（≤1，只做压制不做放大，防梯度爆炸）")
    ap.add_argument("--f-loss-weight", type=float, default=0.10,
                    help="f-loss 辅助权重（arXiv:2609.02748 Eq.3 逐帧2D FFT；"
                         "默认0.10，0=关；作用在 x0hat vs x0 的 x-space 频谱）")
    ap.add_argument("--f-loss-sigma-clip", type=float, default=0.10,
                    help="f-loss 时间权重 1/max(σ,clip)² 的 σ 下限（默认0.10，防低噪除零）")
    ap.add_argument("--f-loss-max-weight", type=float, default=4.0,
                    help="f-loss 时间权重上限（默认4.0，防 σ→0 时权重爆炸）")
    # ===== 2026-12-09 NSPH-V：Noise-Scaled Pseudo-Huber V-Loss =====
    # 三层：① 按噪声区间 EMA 的 target v* 尺度归一化（不追预测误差）
    #       ② Pseudo-Huber（小误差二次/大误差线性，抗异常梯度）
    #       ③ 有界 SNR 权重（复用上面的 w(t)）
    ap.add_argument("--nsph-v-enable", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="主 v-loss 用 NSPH-V 替代裸 MSE（默认开）："
                         "尺度归一化(EMA of Mean(v*²)|σ) + Pseudo-Huber + w(t)。"
                         "--no-nsph-v-enable 回滚旧 MSE+v_w")
    ap.add_argument("--nsph-delta", type=float, default=1.0,
                    help="Pseudo-Huber 的 δ，定义在归一化后的 r 空间（默认1.0）")
    ap.add_argument("--nsph-scale-bins", type=int, default=8,
                    help="σ 分桶数，按桶维护 target v* 二阶矩 EMA（默认8）")
    ap.add_argument("--nsph-scale-decay", type=float, default=0.99,
                    help="尺度 EMA 衰减（默认0.99；来自 target v*，不追模型误差）")
    ap.add_argument("--nsph-scale-eps", type=float, default=1e-6,
                    help="尺度分母 epsilon（防除零）")
    ap.add_argument("--sigma-log-uniform", action="store_true",
                    help="对数均匀 σ 采样：σ=exp(log(min)+u*(log(max)-log(min)))，"
                         "天然倾斜高σ；与 sigma_band_quota 互斥（本开关优先）")
    ap.add_argument("--sigma-log-min", type=float, default=0.02,
                    help="对数采样下界（默认 0.02）")
    ap.add_argument("--sigma-course", action="store_true",
                    help="自适应分阶段 σ 课程：前段高σ(>0.5)、中段全σ、后段低σ；"
                         "步长边界由 --sigma-course-lo/hi 比例给出")
    ap.add_argument("--sigma-course-hi", type=float, default=0.2,
                    help="课程高σ阶段占总步数比例（默认 0.2）")
    ap.add_argument("--sigma-course-lo", type=float, default=0.4,
                    help="课程低σ阶段占总步数比例（默认 0.4）；中段=1-hi-lo")
    # 效果栈引导层 + 兜底层
    ap.add_argument("--hi-lowfreq-loss", type=float, default=0.0,
                    help="高σ低频约束：σ>阈值时对 x0hat 高斯模糊后与 x0 模糊图 MSE，"
                         "强制先学全局结构。典型 0.2。0=关")
    ap.add_argument("--hi-lowfreq-sigma", type=float, default=0.7,
                    help="高σ低频约束生效阈值（默认 0.7）")
    ap.add_argument("--hi-lowfreq-kernel", type=int, default=5,
                    help="高σ低频约束高斯核大小（默认 5）")
    ap.add_argument("--multiscale-anti", type=float, default=0.0,
                    help="多尺度 anti-collapse：在 1/2、1/4 分辨率下额外做 patch 方差惩罚，"
                         "覆盖中/细格子。典型 0.1。0=关")
    ap.add_argument("--antigrid-fft-loss", type=float, default=0.0,
                    help="频域反网格：σ>阈值时对 x0hat 的中高频能量做惩罚，"
                         "靶向消灭周期性 plaid。典型 0.05。0=关")
    # 2026-11-29: 不引入 pywt，用自包含 lifting Haar 实现 WPT/LWT。
    # 默认 dct 保持旧行为，旧 ckpt / 旧 launcher 不受影响；wpt 可热启动。
    ap.add_argument("--antigrid-method", choices=("dct", "wpt"), default="dct",
                    help="反网格实现：dct=旧 DCT-II 中频环带（默认）；"
                         "wpt=小波包高频子带能量，零外部依赖")
    ap.add_argument("--antigrid-wpt-levels", type=int, default=3,
                    help="WPT 分解层数（默认 3，叶子 64 个子带）")
    ap.add_argument("--wpt-levels", type=int, default=3,
                    help="x0 WPT 局部频带 loss 的分解层数：2=16 带，3=64 带（默认 3）")
    ap.add_argument("--wpt-collapse-alpha", type=float, default=0.5,
                    help="坍塌阈值 τ_b = alpha × 目标子带能量（目标相关，默认 0.5）")
    ap.add_argument("--wpt-collapse-gain", type=float, default=2.0,
                    help="坍塌 patch 的额外监督放大系数（默认 2.0，0=关）")
    ap.add_argument("--wpt-collapse-mode", choices=("ema", "detach", "none"), default="ema",
                    help="坍塌检测梯度路径：ema=EMA 平滑（默认，抗欺骗最强，"
                         "8步逃逸实验 loss 仅降 0.44 vs detach 0.54）；"
                         "detach=完全阻断；none=可微（存在逃避通道）")
    ap.add_argument("--wpt-collapse-ema-decay", type=float, default=0.9,
                    help="坍塌检测 EMA 衰减（默认 0.9）")
    ap.add_argument("--aa-patchify", action="store_true",
                    help="E1: patchify 前加 [1,2,1] FIR 抗混叠低通预滤波；"
                         "零门控起步、state_dict 仅新增 aa_filter.gate，可热启动")
    # 2026-11-29 MRSE-UDiT：多分辨率空间交换 + E5 等变 + E6 塌陷感知
    ap.add_argument("--mrse", action="store_true",
                    help="MRSE-UDiT：encoder 前插入多分辨率空间交换（默认关，零门控热启动）")
    ap.add_argument("--mrse-levels", type=int, default=2,
                    help="MRSE 金字塔级数（token 14x24 实测只够 2 级，默认 2）")
    ap.add_argument("--mrse-projection-dim", type=int, default=128,
                    help="E4 跨尺度轻量通道投影维度（默认 128）")
    ap.add_argument("--mrse-every", type=int, default=2,
                    help="MRSE 重型 loss（E5 shift 双前向）隔步触发：每 N 步一次，1=每步")
    ap.add_argument("--mrse-collapse-weight", type=float, default=0.0,
                    help="E6 WPT collapse map -> 可靠性图 BCE 监督权重（0=关）")
    ap.add_argument("--mrse-tv-weight", type=float, default=0.0,
                    help="E6 可靠性图 TV 正则权重（0=关）")
    ap.add_argument("--mrse-shift-weight", type=float, default=0.0,
                    help="E5 route-shift 一致性 loss 权重（0=关；不含双前向输出一致性）")
    ap.add_argument("--mrse-shift-delta", type=float, nargs=2, default=None,
                    help="E5 分数位移 (dy,dx)，单位 latent 像素，如 0.5 0.5")
    # 2026-11-29 UAAP-UDiT：统一抗混叠金字塔（与 mrse/pyramid 互斥）
    ap.add_argument("--uaap", action="store_true",
                    help="UAAP-UDiT：encoder fine -> analyze coarse -> bottleneck -> "
                         "ilwt2 synthesize fine；与 --mrse/--pyramid 互斥，零门控热启动")
    ap.add_argument("--uaap-levels", type=int, default=1,
                    help="UAAP Haar 分解级数（1=14x24->7x12 两级，默认 1）")
    ap.add_argument("--uaap-projection-dim", type=int, default=128,
                    help="UAAP E4 跨尺度轻量通道投影维度（默认 128）")
    ap.add_argument("--uaap-reliability-hidden", type=int, default=32,
                    help="UAAP E6 可靠性图隐藏通道（默认 32）")
    ap.add_argument("--uaap-detail-gate-init", type=float, default=0.0,
                    help="UAAP E6 细节保底回注门控初值（0=严格 ilwt2 重建）")
    ap.add_argument("--uaap-every", type=int, default=2,
                    help="UAAP E6 loss 隔步触发：每 N 步一次，1=每步")
    ap.add_argument("--uaap-collapse-weight", type=float, default=0.0,
                    help="UAAP E6 collapse map -> 可靠性图监督权重（0=关）")
    ap.add_argument("--uaap-tv-weight", type=float, default=0.0,
                    help="UAAP E6 可靠性图 TV 正则权重（0=关）")
    ap.add_argument("--uaap-shift-weight", type=float, default=0.0,
                    help="UAAP 统一 E5 route-shift 一致性 loss 权重（0=关）")
    ap.add_argument("--uaap-shift-delta", type=float, nargs=2, default=None,
                    help="UAAP E5 分数位移 (dy,dx)，单位 latent 像素，如 0.5 0.5")
    ap.add_argument("--loss-clip-sigma", type=float, default=0.0,
                    help="loss 截断：单样本 loss > batch mean+σ×std 时截断。"
                         "典型 3.0。0=关")
    # 2026-11-29 提速优化：隔步触发 + 约束退火
    ap.add_argument("--antigrid-every", type=int, default=2,
                    help="频域反网格隔步触发：每 N 步算一次，1=每步")
    ap.add_argument("--msanti-every", type=int, default=2,
                    help="多尺度 anti-collapse 隔步触发：每 N 步算一次，1=每步")
    ap.add_argument("--msanti-lwt", action="store_true",
                    help="多尺度 anti-collapse 的 1/2、1/4 降采样改用 LWT 的 LL 子带"
                         "（正交、无混叠），替代 avg_pool3d。默认关")
    ap.add_argument("--constraint-anneal", action="store_true",
                    help="约束退火：辅助正则按步线性衰减到 --constraint-anneal-min，"
                         "前期拐杖后期让主 loss 主导")
    ap.add_argument("--constraint-anneal-start", type=int, default=50,
                    help="退火起点步（默认 50）")
    ap.add_argument("--constraint-anneal-end", type=int, default=150,
                    help="退火终点步（默认 150），之后权重=anneal-min")
    ap.add_argument("--constraint-anneal-min", type=float, default=0.1,
                    help="退火后保留的最小权重比例（默认 0.1）")
    ap.add_argument("--dry-run", action="store_true", help="只打印调度与数据检查，不初始化 CUDA")
    ap.add_argument("--allow-recipe-deviation", action="store_true",
                    help="豁免配方守卫。默认拒绝与 2026-12-06 定稿配方不一致的运行；"
                         "仅诊断/消融时显式开启，正式训练不得使用")
    # ===== 进程内常驻模式（2026-12-08 用户亲订，默认开启，可回滚）=====
    # 模型/优化器/数据加载器只初始化一次；跑到 --until-step 后不退出进程，
    # 轮询控制文件等待新目标，收到新目标就原地继续训练（零冷启动）。
    # 回滚：--no-resident 恢复旧的"跑完即退出"行为，由外层 daemon/链路重启续训。
    ap.add_argument("--resident", dest="resident", action="store_true", default=True,
                    help="进程内常驻：跑完目标不退出，等控制文件的新目标继续（默认开）")
    ap.add_argument("--no-resident", dest="resident", action="store_false",
                    help="回滚到旧行为：跑完 --until-step 即退出")
    ap.add_argument("--resident-ctl", default="",
                    help="常驻控制文件路径（默认 <out>/resident_control.json）")
    ap.add_argument("--resident-poll", type=float, default=5.0,
                    help="常驻等待时轮询控制文件的间隔秒数（默认 5s）")
    args = ap.parse_args()

    # 2026-12-09 NSPH-V / f-loss / w(t)：env 透传（启动器显式注入，杜绝静默不启用）。
    # argparse 默认值 = 默认开；env 存在则覆盖（启动器按 CLI 开关注入 0/1）。
    def _env_flag_local(name, cur):
        v = os.environ.get(name, "").strip().lower()
        return bool(cur) if v == "" else v not in ("0", "false", "no", "off")
    for _en, _attr in (
        ("PYRAGATE_V_W_ENABLE", "v_w_enable"),
        ("PYRAGATE_NSPH_V_ENABLE", "nsph_v_enable"),
    ):
        if hasattr(args, _attr):
            setattr(args, _attr, _env_flag_local(_en, getattr(args, _attr)))
    for _en, _attr, _cast in (
        ("PYRAGATE_V_W_SNR_POW", "v_w_snr_pow", float),
        ("PYRAGATE_V_W_MIN", "v_w_min", float),
        ("PYRAGATE_V_W_MAX", "v_w_max", float),
        ("PYRAGATE_F_LOSS_WEIGHT", "f_loss_weight", float),
        ("PYRAGATE_F_LOSS_SIGMA_CLIP", "f_loss_sigma_clip", float),
        ("PYRAGATE_F_LOSS_MAX_WEIGHT", "f_loss_max_weight", float),
        ("PYRAGATE_NSPH_DELTA", "nsph_delta", float),
        ("PYRAGATE_NSPH_SCALE_BINS", "nsph_scale_bins", int),
        ("PYRAGATE_NSPH_SCALE_DECAY", "nsph_scale_decay", float),
        ("PYRAGATE_NSPH_SCALE_EPS", "nsph_scale_eps", float),
    ):
        _ev = os.environ.get(_en, "")
        if _ev != "" and hasattr(args, _attr):
            try:
                setattr(args, _attr, _cast(_ev))
            except ValueError:
                print(f"[env][warn] {_en}={_ev!r} 非法，忽略", flush=True)
    print(f"[nsph-v] enable={getattr(args,'nsph_v_enable',True)} "
          f"delta={getattr(args,'nsph_delta',1.0):g} "
          f"bins={getattr(args,'nsph_scale_bins',8)} "
          f"decay={getattr(args,'nsph_scale_decay',0.99):g} | "
          f"v_w={getattr(args,'v_w_enable',True)} snr_pow={getattr(args,'v_w_snr_pow',2.0):g} "
          f"w=[{getattr(args,'v_w_min',0.25):g},{getattr(args,'v_w_max',1.0):g}] | "
          f"f_loss={getattr(args,'f_loss_weight',0.0):g}", flush=True)

    # --ema 是显式回滚开关：打开时把 decay 补成历史值；显式 --ema-decay 优先。
    if bool(getattr(args, "ema", False)) and float(args.ema_decay) <= 0.0:
        args.ema_decay = 0.999
    print(f"[ema-policy] enabled={float(args.ema_decay) > 0} "
          f"decay={args.ema_decay:g} every={args.ema_every} "
          f"(默认 Raw；--ema 回滚 EMA shadow)", flush=True)
    # 2026-12-08：foreach 实测全量 OOM、chunks4/8 慢于 for-loop（3.2-3.4s/step），
    # 保持默认关；但必须显式打印状态，不再靠 getattr 隐式默认（杜绝静默）。
    print(f"[opt-foreach] enabled={bool(getattr(args, 'opt_foreach', False))} "
          f"chunks={int(getattr(args, 'opt_foreach_chunks', 4))} "
          f"(默认 OFF：21GB 实测 OOM/更慢；--opt-foreach 显式开启)", flush=True)

    # 2026-12-06 用户拍板、2026-12-10 改称 ISARA-GAP：五组件全部默认开启，保留显式关闭。
    # 用 setdefault：外部显式设值（含设 0 / full / forward）优先，保证可回滚。
    #   BSA       PYRAGATE_ATTN_BACKEND=bsa   关：显式设 full
    #   CREPA     ISARA_CREPA_WEIGHT=0.5      关：显式设 0
    #   GPA       ISARA_ALIGN_PATH=both       关：显式设 forward
    os.environ.setdefault("PYRAGATE_ATTN_BACKEND", "bsa")
    # BSA 自适应门控默认关（=1 会在实测加速<10% 时回退 SDPA，使"默认开"静默失效）。
    # 显式设 PYRAGATE_BSA_ADAPTIVE=1 可恢复自适应回退。
    os.environ.setdefault("PYRAGATE_BSA_ADAPTIVE", "0")
    os.environ.setdefault("ISARA_CREPA_WEIGHT", "0.5")
    os.environ.setdefault("ISARA_ALIGN_PATH", "both")

    # 2026-12-06 定稿配方守卫：与正式配方不一致直接拒绝训练（fail-fast）。
    # 正式配方 = Min-SNR 5.0 / text_dropout 0.2 / **无 EMA（Raw）** /
    #            isara 模式 + BSA(bsa, 无自适应回退) + CREPA 0.5 + GPA both。
    # 消融/诊断须显式 --allow-recipe-deviation，且日志会打 WARN。
    _recipe = {
        "min_snr_gamma": (float(getattr(args, "min_snr_gamma", 0.0)), 5.0),
        "text_dropout":  (float(getattr(args, "text_dropout", 0.0)), 0.2),
        "ema_decay":     (float(getattr(args, "ema_decay", 0.0)), 0.0),
        "isara_mode":    (str(getattr(args, "isara_mode", "")), "isara"),
    }
    _env_recipe = {
        "PYRAGATE_ATTN_BACKEND": (os.environ.get("PYRAGATE_ATTN_BACKEND", ""), "bsa"),
        "PYRAGATE_BSA_ADAPTIVE": (os.environ.get("PYRAGATE_BSA_ADAPTIVE", ""), "0"),
        "ISARA_CREPA_WEIGHT":    (float(os.environ.get("ISARA_CREPA_WEIGHT", "0") or 0), 0.5),
        "ISARA_ALIGN_PATH":      (os.environ.get("ISARA_ALIGN_PATH", ""), "both"),
    }
    _bad = []
    for _k, (_got, _want) in list(_recipe.items()) + list(_env_recipe.items()):
        if isinstance(_want, float):
            if abs(float(_got) - _want) > 1e-9:
                _bad.append(f"{_k}={_got} != {_want}")
        elif str(_got).strip().lower() != str(_want).strip().lower():
            _bad.append(f"{_k}={_got} != {_want}")
    if _bad:
        _msg = ("与 2026-12-06 定稿配方不一致: " + "; ".join(_bad) +
                "。正式训练拒绝启动；消融/诊断请显式加 --allow-recipe-deviation。")
        if not bool(getattr(args, "allow_recipe_deviation", False)):
            raise SystemExit("[recipe][fatal] " + _msg)
        print("[recipe][WARN] " + _msg + "（已豁免，本次非定稿配方）", flush=True)
    else:
        print(f"[recipe] OK Min-SNR=5.0 text_dropout=0.2 "
              f"EMA={'off(Raw)' if float(args.ema_decay) <= 0 else args.ema_decay} "
              "isara+BSA+CREPA0.5+GAP-both", flush=True)
        # 2026-12-08 NaN 守卫启动状态显式打印（消除静默；默认开，=0 回滚）
        print(f"[nan-guard] adafactor_finite={_env_flag('SAKIKO_ADAFACTOR_FINITE_GUARD', True)} "
              f"ckpt_finite={_env_flag('SAKIKO_CKPT_FINITE_GUARD', True)} "
              f"rollback=SAKIKO_*_GUARD=0", flush=True)
    if not (0.0 <= args.t_sigma_min <= args.t_sigma_max <= 1.0):
        raise SystemExit(f"t_sigma 范围非法: [{args.t_sigma_min},{args.t_sigma_max}]")
    if not (0.0 <= args.sr_sigma_min <= args.sr_sigma_max <= 1.0):
        raise SystemExit(f"sr_sigma 范围非法: [{args.sr_sigma_min},{args.sr_sigma_max}]")
    if not (0.0 < args.rollout2_mid_sigma < 1.0):
        raise SystemExit(f"rollout2_mid_sigma 必须在 (0,1): {args.rollout2_mid_sigma}")
    if args.rollout2 and args.self_renoise:
        raise SystemExit("--rollout2 与 --self-renoise 互斥，只能开一个")
    if not (0.0 <= args.t_high_ratio <= 1.0):
        raise SystemExit(f"t_high_ratio 非法: {args.t_high_ratio}")
    try:
        args._sigma_bands = parse_sigma_band_quota(args.sigma_band_quota)
    except ValueError as _e:
        raise SystemExit(f"[sigma-band-quota] {_e}")
    if args._sigma_bands:
        print("[sigma-band-quota] " + " ".join(
            f"[{lo:.2f},{hi:.2f}):{w:.2f}" for lo, hi, w in args._sigma_bands), flush=True)
    try:
        args._lag_set = parse_lagrange_set(args.lagrange_constraints)
    except ValueError as _e:
        raise SystemExit(f"[lagrange] {_e}")
    if args._lag_set:
        print(f"[lagrange] constraints={sorted(args._lag_set)} mode={args.lagrange_mode} "
              f"lr={args.lagrange_lr} kp={args.lagrange_kp} "
              f"max={args.lagrange_lambda_max} ema={args.lagrange_ema} "
              f"growth={args.lagrange_max_growth} bootstrap={args.lagrange_bootstrap} "
              f"spike_loss_ratio={args.lagrange_spike_loss_ratio}", flush=True)
    if args.lagrange_mode == "replace" and args._lag_set:
        # replace 模式必须把对应固定权重清零，否则同一约束会被罚两次。
        if "patch" in args._lag_set:
            args.anti_collapse = 0.0
        if "hf" in args._lag_set:
            args.x0_hp_loss = 0.0
        if "fdiff" in args._lag_set:
            args.frame_diff_ratio_loss = 0.0
        print("[lagrange] replace: 对应固定权重已归零", flush=True)

    if bool(getattr(args, "hf_gen", True)) and args.x0_hp_loss <= 0 and "hf" not in args._lag_set:
        print("[hf-gen][warn] 高频残差头已启用，但 x0_hp_loss=0 且 hf 不在 "
              "--lagrange-constraints；该头将保持零输出。要训练它，至少给 "
              "--x0-hp-loss>0 或 --lagrange-constraints 加 hf。", flush=True)
    if bool(getattr(args, "patch_subpixel", False)) and float(getattr(args, "head_final_lr", 0.0)) <= 0.0:
        print("[ab-freq][warn] patch_subpixel=True 但 head-final-lr=0："
              "final_proj 若保持零初始化/冻结，patch_sub 的第一步梯度会被截断，"
              "从零训练请至少给 --head-final-lr 3e-5（建议 1e-3 起步）。", flush=True)
    if args.freq_route_rank <= 0:
        raise SystemExit(f"freq_route_rank 必须 > 0: {args.freq_route_rank}")
    if args.freq_route_scale < 0.0:
        raise SystemExit(f"freq_route_scale 不能为负: {args.freq_route_scale}")
    if args.freq_route_topk < 0:
        raise SystemExit(f"freq_route_topk 不能为负: {args.freq_route_topk}")
    if args.viability_rho_min >= args.viability_rho_max:
        raise SystemExit(f"viability-rho-min({args.viability_rho_min}) 必须 < "
                         f"rho-max({args.viability_rho_max})")
    if args.gate_stab_target <= 0.0:
        raise SystemExit("gate-stab-target 必须 > 0")
    if args.viability_weight < 0 or args.gate_stab_weight < 0:
        raise SystemExit("viability/gate-stab 权重不能为负")
    if args.hybrid_loss and args.v_loss_weight <= 0:
        raise SystemExit("--hybrid-loss 需要 --v-loss-weight > 0；高 σ 端没有 v 项")
    if args.text_cross_rank < 0:
        raise SystemExit(f"text_cross_rank 不能为负: {args.text_cross_rank}")
    if args.text_cross_decoder_layers < 0:
        raise SystemExit(f"text_cross_decoder_layers 不能为负: {args.text_cross_decoder_layers}")
    if args.band_lr_rank < 0:
        raise SystemExit(f"band_lr_rank 不能为负: {args.band_lr_rank}")
    if args.band_lr_qk_rank < 0 or args.band_lr_vo_rank < 0:
        raise SystemExit("band_lr_qk_rank / band_lr_vo_rank 不能为负")
    if args.band_lr_attn_groups < 0:
        raise SystemExit("band_lr_attn_groups 不能为负")
    # 2026-12-08 L2：SDS 的 text_cross 不再默认关（挂到 enc stem，见 sakiko.sds()）。
    # 只要 text_cross 实际开启，就必须有 token 缓存目录——否则 cross-attn
    # 拿不到 token、整条 L2 路径静默旁路（旧 N7 的行为），违反"默认开 + 不得静默不启用"。
    _tc_on = getattr(args, "text_cross_attn", None)
    _tc_enc = getattr(args, "text_cross_encoder_layers", None)
    _tc_want = (True if _tc_on is True else
                (False if _tc_on is False else
                 # 三态未指定：按工厂。4b5sds / 4b5v3 / 4b5helios 都默认开
                 (args.model in ("4b5sds", "4b5v3", "4b5helios"))))
    if _tc_on is True and _tc_enc == 0:
        _tc_want = False
    if _tc_want and not args.text_token_dir:
        raise SystemExit(
            f"[fatal] --model {args.model} 的 text-cross 已开启（L2：token 序列 -> "
            f"cross-attn -> 空间特征），必须给 --text-token-dir（128/512-token 文本缓存）。"
            f"回滚旧行为：加 --no-text-cross-attn")
    if not _tc_want and args.text_token_dir:
        print("[sds][text] text-cross 已关闭，--text-token-dir 不会被读取"
              "（如需 L2 请去掉 --no-text-cross-attn）", flush=True)
    # 2026-12-08 结构化字段槽：只要字段槽开启且 text_cross 在用，就必须有字段缓存。
    # 静默旁路等于"解析了但没用上"，正是这次要修的问题，所以默认 fail-fast。
    _sfc = getattr(args, "structured_field_cond", None)
    _sfc_want = (True if _sfc is not False else False)
    if _tc_want and _sfc_want and not getattr(args, "text_field_dir", ""):
        if os.environ.get("PYRAGATE_ALLOW_NO_FIELDS", "0") == "1":
            print("[struct-field][warn] 未给 --text-field-dir，字段槽整段旁路"
                  "（PYRAGATE_ALLOW_NO_FIELDS=1 显式允许）", flush=True)
        else:
            raise SystemExit(
                "[fatal] 结构化字段槽默认开启，但没有 --text-field-dir。"
                "字段解析结果必须真正参与生成控制，不能被静默丢弃。"
                "先跑 tools/build_structured_field_tokens.py 生成缓存；"
                "回滚：--no-structured-field-cond（只喂摊平文本 token）")
    # 2026-11-26：允许 0.02~0.3，第三优先级需要 xf=0.08 对照；
    # 旧门禁 [0.1,0.2] 只是早期经验区间，不是硬性安全边界。
    if args.x0_fourier_loss != 0.0 and not (0.02 <= args.x0_fourier_loss <= 0.3):
        raise SystemExit(f"x0_fourier_loss 只接受 0 或 [0.02,0.3]: {args.x0_fourier_loss}")
    # 新增独立权重：支持 0.015（= 原 0.15 的 0.1 倍）用于阶段1消融。
    for _newkey in ("x0_fft_loss", "x0_wpt_loss", "x0_dtcwpt_loss"):
        _v = float(getattr(args, _newkey))
        if _v != 0.0 and not (0.001 <= _v <= 0.3):
            raise SystemExit(f"{_newkey} 只接受 0 或 [0.001,0.3]: {_v}")
    if args.repa_weight > 0.0:
        _repa_dir = str(args.repa_cache_dir or "").strip()
        if not _repa_dir:
            raise SystemExit("--repa-weight>0 时必须给 --repa-cache-dir（离线 DINOv2 特征缓存目录）")
        if not os.path.isdir(_repa_dir):
            raise SystemExit(f"[fatal] REPA cache 目录不存在: {_repa_dir}")
        if not glob.glob(os.path.join(_repa_dir, "*.pt")):
            raise SystemExit(f"[fatal] REPA cache 目录无 .pt 样本（fail-fast，不静默跳过）: {_repa_dir}")
    return args


def _startup_trace(msg):
    """启动阶段落盘打点：PowerShell 重定向有缓冲，日志看不到时用它定位卡点。"""
    try:
        import time as _t, os as _os
        _trace_path = _os.environ.get("PYRAGATE_TRACE_LOG") or _os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)), "..", "logs", "startup_trace.log")
        with open(_trace_path, "a", encoding="utf-8") as _f:
            _f.write(f"{_t.strftime('%H:%M:%S')} pid={_os.getpid()} {msg}\n")
    except Exception:
        pass


def main():
    args = parse_args()
    if not 0.0 <= float(getattr(args, "text_dropout", 0.0) or 0.0) < 1.0:
        raise SystemExit("[fatal] --text-dropout 必须在 [0,1)；1.0=全 null，训练无文本条件")
    if args.corr_target_min != 0.0:
        raise SystemExit("[fatal] corr loss 已改为单边 defect 上限；--corr-target-min 必须为 0，"
                         "旧双向 band 会主动降低 patch 相关性")
    if not 0.0 <= args.corr_target_max <= 2.0:
        raise SystemExit("[fatal] --corr-target-max 必须在 [0,2]，对应真实 corr 缺陷 1-corr")
    if args.corr_loss < 0:
        raise SystemExit("[fatal] --corr-loss 不能为负")
    _TRAIN_CONFIG.clear()
    _TRAIN_CONFIG.update(vars(args))
    if args.until_step > args.steps:
        args.until_step = args.steps
    # 2026-12-08 WSL native allocator：expandable_segments 在 ROCm wheel 上坏，
    # 关掉后 native 分配器碎片多，0.93 cap 在峰值 18.26GB 时只剩几百 MB 扛不住
    # 下一次分配。上限从硬编码 0.95 改为 env 可调，WSL 默认 0.96（cap≈19.16GB，
    # 留 ~0.9GB 碎片余量）；回滚 PYRAGATE_MEM_FRAC_CAP=0.95 恢复旧硬上限。
    _mem_cap = float(os.environ.get("PYRAGATE_MEM_FRAC_CAP", "0.96"))
    if args.mem_frac > _mem_cap:
        print(f"[warn] mem_frac 过高，降到 {_mem_cap} "
              f"(回滚 PYRAGATE_MEM_FRAC_CAP=0.95)", flush=True)
        args.mem_frac = _mem_cap
    if 0.0 < float(args.hi_grad_clip) < float(args.grad_clip):
        print("[warn] F3: --hi-grad-clip < --grad-clip；高σ分支不再被后者额外缩小，"
              "按 --grad-clip 保护。若要改变高σ学习强度，请联动 "
              "--x0-high-sigma-weight / --min-snr-gamma。", flush=True)
    # 常驻模式：控制文件可把目标提升到 --until-step 之外，循环会继续引用
    # sch[step-1]。故必须一次构建到 --steps 全程（默认 16000），否则目标一提升
    # 就越界。non-resident 维持原样（只构建到 until_step），行为逐字节不变。
    _sch_cap = args.steps if getattr(args, "resident", False) else args.until_step
    sch = build_schedule(_sch_cap, args.p1_until, getattr(args, "p2_until", 7000))
    if not sch:
        raise SystemExit("[fatal] 调度为空")
    if getattr(args, "resident", False):
        print(f"[resident] 进程内常驻=ON 控制文件={args.resident_ctl or os.path.join(args.out, 'resident_control.json')} "
              f"初始目标=step{args.until_step} 上限=step{args.steps} "
              f"轮询={args.resident_poll}s（回滚：--no-resident）", flush=True)
    if args.dry_run:
        print_schedule(sch, args)
        return

    _load_runtime()  # 真正开训前才 import torch；dry-run 不触发 ROCm
    # 2026-12-03：torch 2.14+rocm10.2 下 device 0 是核显(gfx1036)，且 FLASH/EFFICIENT
    # SDPA 后端在 gfx1100 上报 hipErrorInvalidImage。统一选独显 + 强制 MATH。
    from gpu_env_fix import apply_gpu_env_fix
    apply_gpu_env_fix()
    # 2026-12-08 WSL 迁移修复：HIP context 必须在 with torch.device("cuda") 构建前
    # 初始化，否则 conv 初始化抛 hipErrorInvalidValue（严格 A/B：预热前失败、
    # 先建 1 个 cuda 张量后成功）。默认开，日志可见；
    # 回滚：PYRAGATE_CUDA_WARMUP=0（A/B 对照旧行为）。
    if str(os.environ.get("PYRAGATE_CUDA_WARMUP", "1")).strip().lower() not in (
            "0", "false", "no", "off") and torch.cuda.is_available():
        try:
            _warm = torch.zeros(1, device="cuda")
            del _warm
            torch.cuda.synchronize()
            print("[cuda-warmup] HIP context initialized (回滚: PYRAGATE_CUDA_WARMUP=0)",
                  flush=True)
        except Exception as _we:
            print(f"[cuda-warmup][warn] 预热失败: {_we}", flush=True)
    _startup_trace("runtime imported")
    # 2026-11-25: seed 设置原先在 _load_runtime() 之前引用 torch，带 --seed 必 NameError。
    if getattr(args, "seed", 0):
        import random as _random
        _random.seed(int(args.seed))
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))
        print(f"[seed] torch/cuda/python RNG fixed to {args.seed}", flush=True)
    # 常驻模式：sch 全程构建（供 sch[step-1] 索引），但数据预检/展示只覆盖
    # "初始目标之内"的阶段。否则 P1 起步（只需 ds1）会因全程 schedule 含
    # P2/P3/P4 而误要求 ds2/ds3/ds4，直接 fail-fast。未来目标提升跨阶段时
    # 用到对应数据集会在训练时自然报错（懒校验），不会静默退化。
    _validate_sch = ([x for x in sch if x.step <= args.until_step]
                     if getattr(args, "resident", False) else sch)
    if getattr(args, "resident", False):
        _need_now = sorted({x.ds for x in _validate_sch})
        print(f"[resident] 数据预检范围=step1..{args.until_step} 需数据集={_need_now}"
              f"（跨阶段抬目标时需显式配置对应 ds，否则训练时明确报错）", flush=True)
    data = validate_data(_validate_sch, args)
    _startup_trace("validate_data done")

    # 数据侧审计：E[x0^2] 直接决定零预测基线，先报出来再开训（2026-11-23 新增）
    for key in ("ds1", "ds3", "ds4"):
        if data.get(key):
            _startup_trace(f"stats {key} begin n={len(data[key])}")
            st = latent_dataset_stats(data[key])
            _startup_trace(f"stats {key} done")
            if st:
                print(f"[data-stat] {key} n={st['n']} mean={st['mean']:+.4f} std={st['std']:.4f} "
                      f"E[x2]={st['e2']:.4f} -> 零预测MSE≈{st['zero']:.3f}", flush=True)
    if data.get("ds2"):
        st = latent_dataset_stats(data["ds2"])
        if st:
            print(f"[data-stat] ds2 x0 n={st['n']} E[x2]={st['e2']:.4f}", flush=True)

    assert torch.cuda.is_available(), "需要 GPU（ROCm/CUDA）"

    # 结构开关必须与 ckpt 一致。新 ckpt 有轻量 sidecar，构建 4B 模型前即可继承；
    # 旧 ckpt 没有 sidecar 时，在 load 处做严格 mismatch 拒绝（见下）。
    if args.resume and os.path.isfile(args.resume + ".config.json"):
        try:
            with open(args.resume + ".config.json", encoding="utf-8") as f:
                side = json.load(f)
            saved = list(side.get("full_head_disable", []) or [])
            if saved and not args.full_head_disable:
                args.full_head_disable = saved
                # _TRAIN_CONFIG 在 sidecar 之前已经 update(vars(args))，必须同步，
                # 否则新 ckpt 的 train_config 会记成空 list，下一次 resume 自相矛盾。
                _TRAIN_CONFIG["full_head_disable"] = list(saved)
                print(f"[resume] sidecar full_head_disable={saved}", flush=True)
            for _key in ("patch_subpixel", "hf_raw_hp", "aa_patchify", "mrse", "uaap"):
                if bool(side.get(_key, False)) and not bool(getattr(args, _key, False)):
                    setattr(args, _key, True)
                    _TRAIN_CONFIG[_key] = True
                    print(f"[resume] sidecar {_key}=True", flush=True)
            if "mrse_levels" in side:
                args.mrse_levels = int(side["mrse_levels"])
            if "mrse_projection_dim" in side:
                args.mrse_projection_dim = int(side["mrse_projection_dim"])
            if "uaap_levels" in side:
                args.uaap_levels = int(side["uaap_levels"])
            if "uaap_projection_dim" in side:
                args.uaap_projection_dim = int(side["uaap_projection_dim"])
        except Exception as e:
            print(f"[resume][warn] sidecar 读取失败: {e}", flush=True)
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    device, dtype = "cuda", torch.bfloat16
    _startup_trace("cuda fraction set")

    free, total = torch.cuda.mem_get_info()
    _startup_trace(f"mem_get_info free={free/1e9:.2f}")
    print(f"[env] {torch.cuda.get_device_name(0)} free {free/1e9:.2f}/{total/1e9:.2f}GB "
          f"mem_frac={args.mem_frac} bf16 Adafactor accum={args.accum}", flush=True)
    _startup_trace("before model build")

    # 2026-11-23 实测：ROCm/Windows 上在 CPU 构建 4B 模型要 20+ 分钟（参数初始化逐层走 CPU）；
    # 直接 GPU + bf16 构建实测 1.6 秒。默认走 GPU-bf16，失败才回退 CPU。
    old_dtype = torch.get_default_dtype()
    try:
        with torch.device("cuda"):
            torch.set_default_dtype(torch.bfloat16)
            model = build_model(args.model, args)
        model = model.to(device).to(dtype).train()
        # NAN_MOD=1：按模块名挂前向探针，定位第一个输出非有限的模块。
        # 默认关闭；只在 NAN_MOD 环境变量显式开启时注册，生产路径零开销。
        if os.environ.get("NAN_MOD") == "1":
            _nan_watch = ("gspx", "nasr", "spb", "sr_shared_proj",
                          "sds_hwm_bridge", "plan_cond", "helios_struct_mem",
                          "helios_ebm_gate", "msp", "full_head",
                          "enc_blocks.", "dec_blocks.", "bottleneck.")
            _nan_hits = {"n": 0}

            def _mk_nan_hook(_nm):
                def _hook(_mod, _inp, _out):
                    if _nan_hits["n"] >= 12:
                        return
                    _tensors = []
                    if isinstance(_out, torch.Tensor):
                        _tensors = [_out]
                    elif isinstance(_out, (tuple, list)):
                        _tensors = [x for x in _out if torch.is_tensor(x)]
                    elif isinstance(_out, dict):
                        _tensors = [x for x in _out.values() if torch.is_tensor(x)]
                    for _t in _tensors:
                        if _t.numel() and not torch.isfinite(_t.detach()).all():
                            _nan_hits["n"] += 1
                            print(f"[NAN-MODULE] {_nm} shape={tuple(_t.shape)} "
                                  f"bad={int((~torch.isfinite(_t.detach())).sum())} "
                                  f"hit={_nan_hits['n']}", flush=True)
                            break
                return _hook

            for _nm, _mod in model.named_modules():
                if any(_nm == w or _nm.startswith(w) for w in _nan_watch):
                    _mod.register_forward_hook(_mk_nan_hook(_nm))
            print("[nan-mod] 前向 NaN 探针已注册", flush=True)
        # 2026-11-30 审计 P2：SDS 工厂 repa_dim=0（无 repa_proj/tap），
        # 若 CLI 仍带默认 --repa-weight>0，训练循环会 fatal。此处显式归零+告警，
        # 保留非 SDS 模型的 fail-fast 接线保护不变。
        if (bool(getattr(model, "sds", False))
                and int(getattr(model.cfg, "repa_dim", 0) or 0) == 0
                and float(getattr(args, "repa_weight", 0.0)) > 0):
            print("[sds][repa] SDS 无 REPA tap（repa_dim=0），自动将 --repa-weight "
                  f"{args.repa_weight} 归零（P2 修复；非 SDS 模型不受影响）", flush=True)
            args.repa_weight = 0.0
        # 2026-11-26 fusion 接线（集成线）：惰性模块必须在 resume 加载 / 优化器
        # 创建之前构造，新参数才进 state_dict 顺序比较与优化器分组。
        # 关闭时不注册任何新参数，state_dict 与旧 ckpt 逐 key 一致。
        _fh_early = getattr(model, "full_head", None)
        if args.band_head_lr:
            if _fh_early is None or not hasattr(_fh_early, "set_band_lr"):
                raise SystemExit("[fatal] --band-head-lr 已开，但 full_head 无 set_band_lr 接口"
                                 "（band_head_lr.py 未落地？）")
            _fh_early.set_band_lr(True, enable_high=False)
            # 惰性构造发生在模型 .to(device) 之后，显式把新子模块搬到 GPU/bf16。
            if getattr(_fh_early, "bandlr", None) is not None:
                _fh_early.bandlr.to(device).to(dtype)
            print("[fusion] band_head_lr 已在模型构建后立即启用（惰性构造 bandlr.*，high 冻结）",
                  flush=True)
        model.semproj = None
        if args.semantic_proj:
            try:
                from semantic_proj import LatentSemanticProj
            except ImportError as _e:
                raise SystemExit(f"[fatal] semantic_proj.py 未找到，--semantic-proj 无法启用: {_e}")
            with torch.device("cuda"):
                model.semproj = LatentSemanticProj(
                    in_channels=int(getattr(model.cfg, "in_channels", 48)),
                    clip_dim=512, rank=64, enabled=True)
            model.semproj = model.semproj.to(device).to(dtype)
            # 占位：当前无离线 CLIP 帧级特征缓存，不解码视频、不拉 CLIP 大模型；
            # 挂载后整体冻结，不进任何损失回路。
            model.semproj.freeze()
            print("[semproj] 占位：模块已挂载（前缀 semproj.），无 CLIP 目标缓存，冻结且不接损失",
                  flush=True)
        model.ldistill = None
        if args.latent_distill:
            try:
                from latent_distill import OnlineLowRankDistill  # noqa: F401
            except ImportError as _e:
                raise SystemExit(f"[fatal] latent_distill.py 未找到，--latent-distill 无法启用: {_e}")
            raise SystemExit("[fatal] --latent-distill 需要在线冻结教师同步前向；当前离线 v_teacher "
                             "缓存模式无教师挂载，按契约禁止静默跑空 loss。")
        torch.set_default_dtype(old_dtype)
        _startup_trace("model built on GPU")
    except Exception as e:
        torch.set_default_dtype(old_dtype)
        _startup_trace(f"GPU build FAILED {str(e)[:200]}")
        print(f"[fatal] GPU build failed: {str(e)[:300]}", flush=True)
        import traceback
        traceback.print_exc()
        raise
    args.t_dim = model.cfg.t_emb_dim
    args.cond_dim = model.cfg.cond_dim
    args.in_channels = model.cfg.in_channels

    # 顺序很重要（2026-11-23 修正）：F2 必须**先**做，再 warmstart。
    # 旧代码先 warmstart 再 F2，而 reinit_linear_teacher_spectrum 会遍历所有 Linear，
    # 把刚拷进来的 patch/head/cond_proj/ada.1 又重设成 N(0,0.02) —— 等于 warmstart 白做。
    if not args.resume and args.init_std > 0:
        from sakiko import reinit_linear_teacher_spectrum
        n = reinit_linear_teacher_spectrum(model, std=args.init_std)
        print(f"[init] F2 谱初始化 std={args.init_std} 重设 {n} 个 Linear（零初始化层保持 0）", flush=True)

    if args.warmstart and not args.resume:
        if args.warmstart_mode == "modulation":
            from teacher_warmstart import warmstart_modulation_only as _warm, format_report
        else:
            from teacher_warmstart import warmstart_from_teacher as _warm, format_report
        rep = _warm(model, args.warmstart)
        print(format_report(rep), flush=True)
        if not rep["ok"]:
            print("[warn] warmstart 未完全成功", flush=True)

    start_step = 1
    resume_train_state = {}
    resume_optim_state = {}
    if args.resume and os.path.isfile(args.resume):
        # 2026-12-04 修续训加载 OOM：不再 map_location=device 把整档直拉独显。
        # 旧路径 model(~6.5GB) + ema_state(~6.4GB) + optimizer_state 同时驻留 GPU，
        # 与已在 GPU 上构建的模型叠加，19.98GB 直接爆显存（OOM 栈在
        # restore_location -> obj.to(device)）。改为先落 CPU 反序列化，再把续训
        # 用不到的大 blob 立刻弹出释放：
        #   - ema_state：续训不回填 EMA，_EMA_STATE 在 _ema_init 按当前 decay 全新建；
        #   - optimizer_state：--reset-optim 丢弃旧动量，不进优化器。
        # 只保留 model 权重做 CPU->GPU 逐张量拷贝（load_state_dict 单张量暂存）。
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        # EMA 续训不回填：先弹出 ema_state 并立即释放，不保留任何引用。
        _dropped_ema = ck.pop("ema_state", None)
        del _dropped_ema
        # NSPH-V 尺度 EMA 回填（仅 8 个 float，统计连续；旧 ckpt 无此 key 则冷启动重建）
        _nsph_ck = ck.pop("nsph_scale_state", None)
        if (isinstance(_nsph_ck, dict) and torch.is_tensor(_nsph_ck.get("m2"))
                and bool(getattr(args, "nsph_v_enable", True))):
            _NSPH_SCALE_STATE["m2"] = _nsph_ck["m2"].detach().float().clone()
            _NSPH_SCALE_STATE["bins"] = int(_nsph_ck.get("bins", 8))
            _NSPH_SCALE_STATE["decay"] = float(_nsph_ck.get("decay", 0.99))
            print(f"[nsph-v] 尺度 EMA 从 ckpt 恢复 bins={_NSPH_SCALE_STATE['bins']} "
                  f"m2={[round(float(x), 4) for x in _NSPH_SCALE_STATE['m2'][:4]]}...",
                  flush=True)
        resume_train_state = dict(ck.get("train_state") or {})
        resume_optim_state = dict(ck.get("optimizer_state") or {})
        resume_optim_names = dict(ck.get("optimizer_param_names") or {})
        if bool(getattr(args, "reset_optim", False)):
            # reset-optim 从零动量：optimizer_state / 名称表不进优化器，提前释放。
            ck.pop("optimizer_state", None)
            ck.pop("optimizer_param_names", None)
            resume_optim_state = {}
            resume_optim_names = {}
        ck_sd, model_sd = ck["model"], model.state_dict()

        # 2026-12-02 分区初始化：KEEP 分区继承低噪声已训权重，FRESH 分区不写入
        # load_state_dict，让模型构造时的初始化值原样保留。不生成 7GB 中间 ckpt。
        _partition_plan = None
        _partition_fresh_ck = None
        if getattr(args, "partition_init", False):
            try:
                from partition_init import (build_plan, filter_state_dict,
                                            format_report, audit_fresh_initialized)
            except ImportError:
                from model.partition_init import (build_plan, filter_state_dict,
                                                  format_report, audit_fresh_initialized)
            _policy = str(getattr(args, "partition_policy", "default") or "default")
            _partition_plan = build_plan(model_sd.keys(), _policy)
            _partition_fresh_ck = ck_sd          # 审计用：未过滤的旧权重
            # 传入 model_sd：形状已变的 KEEP key 自动降级 FRESH（架构更新后属预期），
            # 保持构造初始化继续训练，不再触发下游 "resume 形状不匹配" fatal。
            ck_sd, _pstats = filter_state_dict(ck_sd, _partition_plan,
                                                  model_sd=model_sd)
            print(format_report(_partition_plan, _pstats), flush=True)
            # 新实验语义：优化器零动量、不继承 EMA / 样本进度，step 从 1 开始
            resume_train_state = {}
            resume_optim_state = {}
            args.reset_optim = True

        # 2026-11-23：strict=False 会「静默」跳过形状不符的权重。结构一改（例如
        # ada_embedder 输出 3072→18432）旧 ckpt 就会丢层且不报错，训练看似继续、
        # 实际条件通路是随机的。这里先显式比对形状，不符直接拒绝续训。
        bad = [k for k, v in ck_sd.items()
               if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape)]
        if bad:
            raise SystemExit(
                f"[fatal] resume 形状不匹配 {len(bad)} 项（例：{bad[:3]}），"
                f"结构与 checkpoint 不一致，拒绝续训。请从 step1 重训或换匹配的 ckpt。")
        missing, unexpected = model.load_state_dict(ck_sd, strict=False)
        # 2026-12-09 物理删除 B 路：旧 ckpt 的这些 key 属安全丢弃，不参与 fatal。
        # 与 4014 行的审计白名单同源，仅在此处提前过滤以保证续训不中断。
        _phys_deleted = ("dual_sem_head.sem_proj", "dual_sem_head.sem_codebook",
                         "dual_sem_head.norm_s", "dual_sem_head.sem_down",
                         "dual_sem_head.sem_attn", "dual_sem_head.sem_up",
                         "dual_sem_head.sem_out")
        # 2026-12-09 物理删除 FullGatedHead 9 个死模块（实测 in_optimizer=0、
        # forward 不引用、已 freeze_dead_modules 永久冻结）。旧 ckpt 的这些 key
        # 属安全丢弃；回滚 PYRAGATE_PRUNE_DEAD_MODULES=0 时模型保留模块，不会
        # 产生 unexpected，故此白名单只在默认删除路径生效。
        if str(os.environ.get("PYRAGATE_PRUNE_DEAD_MODULES", "1")).strip().lower() \
                not in ("0", "false", "no", "off"):
            _phys_deleted += (
                "full_head.ssm_low.", "full_head.ssm_high.",
                "full_head.single_branch.", "full_head.cross_film.",
                "full_head.time_mod.", "full_head.sobel_mod.",
                "full_head.ctx_proj.", "full_head.gate_base.",
                "full_head.vlm_offset_mlp.",
            )
        if unexpected:
            _n_before = len(unexpected)
            unexpected = [u for u in unexpected
                          if not any(u.startswith(p) for p in _phys_deleted)]
            # 2026-12-09 SXPL FFN 替换：旧 HG/HGM FFN 权重（.ffn./.s_ffn./.r_ffn.
            # 的 w_d/w_e/w_c/w_o/gate_*/mix.*）属安全丢弃（step0 恒等替换）。
            _sxpl_on_early = str(os.environ.get("PYRAGATE_SXPL_FFN", "1")).strip().lower() \
                not in ("0", "false", "no", "off")
            if _sxpl_on_early:
                def _old_hg_ffn(u):
                    _slot = any(t in u for t in (".ffn.", ".s_ffn.", ".r_ffn."))
                    return _slot and any(p in u for p in (
                        ".w_d", ".w_e", ".w_c", ".w_o", ".gate_spatial",
                        ".gate_temporal", ".temporal_gate", ".log_threshold",
                        ".mix.", "ffn.head"))
                unexpected = [u for u in unexpected if not _old_hg_ffn(u)]
            if len(unexpected) != _n_before:
                print(f"[resume][audit] 已安全丢弃 {_n_before-len(unexpected)} 个"
                      f"物理删除/SXPL 替换的旧 FFN key（回滚：--no-sxpl-ffn）",
                      flush=True)
        # 2026-12-08 全量审计修复：strict=False 的 missing/unexpected 此前静默。
        # 结构切换（attn backend / 新模块）时权重被悄悄丢弃，训练看似继续实则通路随机。
        # 默认：只有 unexpected 且数量>0 才 fatal（多出来的权重说明 ckpt 结构更新）；
        # missing 打印 WARNING（新模块零初始化起步是合法的，如采样端自动结构推断）。
        # 回滚：PYRAGATE_CKPT_STRICT_CHECK=0 恢复旧静默行为。
        if str(os.environ.get("PYRAGATE_CKPT_STRICT_CHECK", "1")).strip().lower() not in (
                "0", "false", "no", "off"):
            if unexpected:
                raise SystemExit(
                    f"[fatal] resume ckpt 有 {len(unexpected)} 个 unexpected 权重"
                    f"（例：{unexpected[:3]}），ckpt 结构比模型新，拒绝静默丢弃。"
                    f"回滚：PYRAGATE_CKPT_STRICT_CHECK=0")
            if missing:
                print(f"[resume][warn] ckpt missing {len(missing)} 个权重"
                      f"（例：{missing[:3]}）；新模块零初始化起步属合法。", flush=True)
        else:
            print("[resume][warn] PYRAGATE_CKPT_STRICT_CHECK=0：跳过 missing/unexpected 校验"
                  "（回滚口径）", flush=True)
        # 2026-12-08 梯度死锁修复：旧 ckpt 里 semantic_token_injector 的
        # out_proj/gate 精确为 0（训练 2202 步从未唤醒），加载后必须就地唤醒，
        # 否则语义 token 链路继续永久零贡献。显式打印，杜绝静默。
        # 回滚：--no-semantic-token-wakeup（A/B 对照用，恢复旧死锁口径）。
        if bool(getattr(args, "semantic_token_wakeup", True)):
            _inj = getattr(model, "semantic_token_injector", None)
            if _inj is not None and hasattr(_inj, "wakeup_if_dead"):
                _woke = _inj.wakeup_if_dead(verbose=True)
                print(f"[semantic-token][wakeup-check] dead_detected_and_fixed={_woke} "
                      f"gate_now={float(_inj.gate.detach()):.3f}", flush=True)
        else:
            print("[semantic-token][wakeup] DISABLED (--no-semantic-token-wakeup "
                  "rollback)：语义链保持 ckpt 原值（可能永久为 0）", flush=True)
        # 2026-12-08 通用死锁哨兵：扫描所有模块的 proj+gate 双零模式。
        # 已唤醒的 semantic injector（gate=0.1）和合法恒等起步（ref/crossmodal
        # proj 非零）都不会命中；任何新出现的同类死锁会被拦下。
        if bool(getattr(args, "zero_init_guard", True)):
            _dead = scan_zero_init_deadlock(model, verbose=True)
            if _dead:
                raise SystemExit(
                    "[fatal] 零初始化死锁哨兵拒绝训练：存在 proj+gate 双零模块，"
                    "梯度全断（参见 [zero-init-guard] 清单）。"
                    "请修复初始化/加唤醒机制；如确需放行用 --no-zero-init-guard。")
        else:
            print("[zero-init-guard] DISABLED (--no-zero-init-guard rollback)："
                  "跳过死锁扫描", flush=True)
        if _partition_plan is not None:
            _aud = audit_fresh_initialized(model, _partition_fresh_ck,
                                           _partition_plan["policy"])
            print(f"[partition-init][audit] FRESH 抽检 {_aud['checked']} 项，"
                  f"与旧权重相同 {len(_aud['identical_to_old'])} 项 "
                  f"({'OK 全部全新初始化' if _aud['ok'] else 'FAIL 分区泄漏: ' + str(_aud['identical_to_old'][:5])})",
                  flush=True)
            if not _aud["ok"]:
                raise SystemExit("[fatal] 分区初始化失败：FRESH 分区被旧权重覆盖")
        # P2-A：text_cross_modules / adaln_text_modules / sigma_adapter_modules
        # 已由 ModuleList 改成普通 list，旧 state_dict 里的镜像双份 key 只在 ckpt
        # 侧出现；它们是可安全丢弃的重复镜像，不是当前架构真的缺层。
        _mirror_prefixes = ("text_cross_modules.", "adaln_text_modules.",
                             "sigma_adapter_modules.")
        _deprecated_lost = {"ref_gate", "crossmodal.gate_a", "crossmodal.gate_b",
                            # 2026-12-08：repa_proj 被 iSARA 取代（isara_mode=isara 时
                            # legacy REPA loss 分支不执行），默认不再构造；旧 ckpt
                            # 里的这两项属安全丢弃，不触发"参数顺序变化"fatal。
                            "repa_proj.weight", "repa_proj.bias",
                            # 2026-12-08 四类死模块删除：旧 ckpt 里这些 key
                            # 属安全丢弃（默认不构造），不触发"参数顺序变化" fatal。
                            # 用 --restore-dead-modules 恢复构造时它们会重新出现。
                            "ref_proj.weight", "ref_proj.bias",
                            "sds_unify.s_proj.weight", "sds_unify.r_proj.weight"}

        # 2026-12-08：VLM cross_injectors 的 key 含动态序号
        # （vlm_injector.cross_injectors.0.q_proj.weight 等），按前缀丢弃。
        _dead_prefixes = ("vlm_injector.cross_injectors.",
                          "head.detail_head.", "head.head_mod.", "head.aux_head.",
                          # 2026-12-09 dual_sem B 路物理删除：旧 ckpt 里这些 key
                          # 属安全丢弃（默认不构造），不触发参数顺序 fatal。
                          "dual_sem_head.sem_proj", "dual_sem_head.sem_codebook",
                          "dual_sem_head.norm_s", "dual_sem_head.sem_down",
                          "dual_sem_head.sem_attn", "dual_sem_head.sem_up",
                          "dual_sem_head.sem_out")
        # 2026-12-09 物理删除 FullGatedHead 9 个死模块（in_optimizer=0、
        # forward 不引用、已永久冻结）。默认删除时旧 ckpt 的这些 key 属安全丢失。
        if str(os.environ.get("PYRAGATE_PRUNE_DEAD_MODULES", "1")).strip().lower() \
                not in ("0", "false", "no", "off"):
            _dead_prefixes = _dead_prefixes + (
                "full_head.ssm_low.", "full_head.ssm_high.",
                "full_head.single_branch.", "full_head.cross_film.",
                "full_head.time_mod.", "full_head.sobel_mod.",
                "full_head.ctx_proj.", "full_head.gate_base.",
                "full_head.vlm_offset_mlp.",
            )

        # 2026-12-09：SXPL 低秩 FFN 替换。被替换掉的 HG-ConvGLU FFN 权重
        # （.ffn.w_d/w_e/w_c/w_o、.r_ffn.w_*）在 sxpl 架构里不再构造，
        # 属安全丢弃；新的 .ffn.core.*/.r_ffn.core.* 是零起步白名单新增。
        _sxpl_ffn_on = str(os.environ.get("PYRAGATE_SXPL_FFN", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        if _sxpl_ffn_on:
            def _is_hg_ffn_key(n):
                # HG-ConvGLU / HGMFused 的 FFN key：四投影 + 门卷积 + HGM mix 分支。
                # 覆盖 sds 双链 .s_ffn./.r_ffn. 与单链 .ffn. 两种命名。
                _is_ffn_slot = any(t in n for t in (".ffn.", ".s_ffn.", ".r_ffn."))
                return _is_ffn_slot and any(p in n for p in (
                    ".w_d", ".w_e", ".w_c", ".w_o",
                    ".gate_spatial", ".gate_temporal", ".temporal_gate",
                    ".log_threshold", ".mix.", "ffn.head"))
        else:
            def _is_hg_ffn_key(n):
                return False

        def _is_mirror_or_deprecated(n):
            return (n in _deprecated_lost or n.startswith(_mirror_prefixes)
                    or n.startswith(_dead_prefixes) or _is_hg_ffn_key(n))

        if missing:
            # missing = 当前模型参数/buffer 在 ckpt 中没有（新架构新增，保持初始化）。
            print(f"[resume][audit] missing_keys={len(missing)}（新参数/buffer，保持初始化）"
                  f" 样例={missing[:5]}", flush=True)
        if unexpected:
            _unexp_mirror = [k for k in unexpected if _is_mirror_or_deprecated(k)]
            _unexp_other = [k for k in unexpected if not _is_mirror_or_deprecated(k)]
            print(f"[resume][audit] unexpected_keys={len(unexpected)} "
                  f"mirror_drop={len(_unexp_mirror)} other={len(_unexp_other)}",
                  flush=True)
            if _unexp_mirror:
                print(f"[resume][audit]   镜像/废弃旧 key 可安全丢弃（前5）: "
                      f"{_unexp_mirror[:5]}", flush=True)
            if _unexp_other:
                print(f"[resume][warn]   非镜像残留旧 key（前5）: {_unexp_other[:5]}",
                      flush=True)
        saved_model_names = list(ck.get("model_param_names") or [])
        now_model_names = [n for n, _ in model.named_parameters()]
        if saved_model_names and saved_model_names != now_model_names:
            extra = [n for n in now_model_names if n not in saved_model_names]
            lost = [n for n in saved_model_names if n not in now_model_names]
            _v32_new_tags = (".text_cross.", ".text_adaln.", ".sigma_adapter.",
                             ".context_tokens.", "context_tokens.", "repa_proj.",
                             "isara_proj.", "sara_text_align.",
                             "syntax_compiler.",
                             # 2026-12-08 L2：结构化字段槽（field_tokens 拼进
                             # text_cross 的 K/V 序列），零初始化 type_emb。
                             "structured_field_slots.")

            def _is_whitelisted_extra(n):
                # 与原 allowed_extra 判定逐字一致：v3.2 子模块用子串识别，
                # 其它新模块用顶层/头内前缀识别；其余一律算未识别新增。
                # 2026-12-09：sem_reread 多层语义重读（新增 13 参数，零起步）是
                # 已知安全新增，纳入白名单，使"删死模块 + 加重读"可共存放行。
                # SXPL FFN 替换后新增的 .ffn.core.* / .r_ffn.core.*（零起步）是
                # 已知安全新增；与旧 HG FFN 的删除共存时走 _pure_delete 放行。
                _sxpl_new = _sxpl_ffn_on and any(
                    t in n for t in (".ffn.core.", ".s_ffn.core.", ".r_ffn.core."))
                return (_sxpl_new
                        or n.startswith(("band_mlp.", "full_head.band_", "full_head.bandlr.",
                                         "freqrouter.", "semproj.", "ldistill.",
                                         "sem_reread."))
                        or any(_t in n for _t in _v32_new_tags))

            _extra_new = [n for n in extra if _is_whitelisted_extra(n)]
            _extra_other = [n for n in extra if not _is_whitelisted_extra(n)]
            _lost_safe = [n for n in lost if _is_mirror_or_deprecated(n)]
            _lost_other = [n for n in lost if not _is_mirror_or_deprecated(n)]
            if extra:
                from collections import Counter as _C
                # v3.2 新模块不是顶层前缀，而是挂在 block 内的子模块：
                # enc_blocks.*.text_cross / bottleneck.*.sigma_adapter 等。
                # 用子串识别，避免 resume 白名单漏掉它们。
                def _pref_of(_n):
                    for _t in _v32_new_tags:
                        if _t in _n:
                            return "NEW:" + _t.strip(".")
                    for _p in ("freqrouter.", "full_head.bandlr.", "semproj.",
                               "ldistill.", "band_mlp.", "full_head.band_"):
                        if _n.startswith(_p):
                            return _p
                    return "OTHER:" + _n.split(".")[0]
                _pref = _C(_pref_of(n) for n in extra)
                print(f"[resume][audit] extra={len(extra)} "
                      f"(whitelist_new={len(_extra_new)} other_new={len(_extra_other)}) "
                      f"lost={len(lost)} (mirror_drop={len(_lost_safe)} "
                      f"other_lost={len(_lost_other)}) prefix={dict(_pref)}",
                      flush=True)
            else:
                print(f"[resume][audit] extra=0 lost={len(lost)} "
                      f"(mirror_drop={len(_lost_safe)} other_lost={len(_lost_other)})",
                      flush=True)
            if _extra_other:
                # 真正未识别的新增可训练参数：不能静默放过，逐项打印名+shape；
                # 仅在 --allow-arch-change --reset-optim 显式分支下才放行。
                _pd = dict(model.named_parameters())
                for _n in _extra_other[:5]:
                    print(f"[resume][warn] 未识别新增参数 name={_n} "
                          f"shape={tuple(_pd[_n].shape) if _n in _pd else '?'}",
                          flush=True)
                print(f"[resume][warn] 未识别新增共 {len(_extra_other)} 项（前5已列）："
                      "不在 v3.2 白名单，必须 --allow-arch-change --reset-optim 显式放行，"
                      "否则拒绝续训。", flush=True)
            if _lost_safe:
                print(f"[resume][audit] lost 镜像/废弃 key 可安全丢弃 {len(_lost_safe)} 项"
                      f"（前5）: {_lost_safe[:5]}", flush=True)
            if _lost_other:
                print(f"[resume][warn] lost 非镜像旧参数 {len(_lost_other)} 项"
                      f"（前5）: {_lost_other[:5]}", flush=True)
            allowed_extra = all(_is_whitelisted_extra(n) for n in extra) if extra else False
            allowed_lost = bool(lost) and all(_is_mirror_or_deprecated(n) for n in lost)
            # 显式 --allow-arch-change --reset-optim 时：优化器状态已清空，
            # ckpt 中当前架构不存在的旧模块权重直接忽略，不做顺序映射校验。
            arch_branch = (bool(getattr(args, "reset_optim", False))
                           and bool(getattr(args, "allow_arch_change", False)))
            # 2026-12-02：纯插入（无删除、无重排）时直接放行。
            # 这是可证明安全的：旧权重按 key 落位，新参数保持构造初始化
            # （HGM mix / GRN 均为零初始化 -> step0 前向逐 bit 不变），
            # 优化器 state 后续按名字重映射（见 _remap_optim_state_by_name）。
            _pure_insert = (not lost) and _is_name_subsequence(
                saved_model_names, now_model_names)
            # 2026-12-08：纯删除（无新增、丢失项全部是可安全丢弃的废弃模块，
            # 如删除死权重 repa_proj）也放行：旧权重按 key 落位，删除项直接丢弃，
            # 优化器动量按名字重映射（_remap_optim_state_by_name 已支持删除）。
            # 2026-12-09：放宽为"新增全是白名单 + 删除全是安全废弃"。
            # 使得"语义重读新增(13) + 死模块删除(79)"能共存放行；
            # 两类都有各自的名字重映射/安全丢弃证据，顺序 fatal 不成立。
            _pure_delete = (all(_is_whitelisted_extra(n) for n in extra)
                            and bool(lost)
                            and all(_is_mirror_or_deprecated(n) for n in lost))
            if _pure_insert:
                print(f"[resume][ok] 纯新增参数 {len(extra)} 项（无删除/无重排）："
                      "按 key 加载旧权重、新参数保持初始化，"
                      "优化器动量按名字重映射", flush=True)
            elif _pure_delete:
                print(f"[resume][ok] 纯删除废弃参数 {len(lost)} 项"
                      f"（前5: {lost[:5]}），可安全丢弃；"
                      "其余权重按 key 加载、优化器动量按名字重映射", flush=True)
            elif args.allow_arch_change and ((not lost or allowed_lost or arch_branch)
                    and (allowed_extra or getattr(args, "reset_optim", False))):
                _dropped = len(lost) if arch_branch else 0
                print(f"[resume][warn] 架构扩展放行：新增 {len(extra)} 项，"
                      f"丢弃当前架构不存在的旧模块 {_dropped} 项，"
                      f"按 key 加载旧权重、新参数保持初始化"
                      f"{'（已 --reset-optim，旧动量丢弃）' if getattr(args, 'reset_optim', False) else ''}",
                      flush=True)
            else:
                n = min(len(saved_model_names), len(now_model_names))
                first = next((i for i in range(n)
                              if saved_model_names[i] != now_model_names[i]), n)
                raise SystemExit(
                    f"[fatal] 参数注册顺序变化：ckpt 与当前模型第 {first} 项起不一致 "
                    f"(ckpt={saved_model_names[first:first+2]}, "
                    f"当前={now_model_names[first:first+2]}；"
                    f"lost={lost[:2]}, extra={extra[:2]})。"
                    "优化器状态按顺序映射，继续加载会静默错位；请恢复模块注册顺序，"
                    "或显式传 --allow-arch-change --reset-optim 做新架构分支。")
        saved_disable = list((ck.get("train_config", {}) or {}).get("full_head_disable", []) or [])
        if not saved_disable:
            # 兼容 2026-11-26 之前写出的 ckpt：train_config 在 sidecar 继承前生成，
            # 可能是空 list，但顶层 full_head_disable 已是真实值。
            saved_disable = list(ck.get("full_head_disable", []) or [])
        now_disable = list(getattr(model.cfg, "full_head_disable", ()) or [])
        if set(saved_disable) != set(now_disable):
            raise SystemExit(
                f"[fatal] full_head_disable 不一致：ckpt={saved_disable} "
                f"当前={now_disable}。续训必须显式传同样的 --full-head-disable，"
                "否则会静默启用 ckpt 里关闭/随机初始化的子模块。")
        if saved_disable:
            print(f"[resume] full_head_disable 一致 {saved_disable}", flush=True)
        if _partition_plan is not None:
            # 分区初始化 = 新实验：训练目标/噪声课程全部重来，不能继承旧 step。
            start_step = 1
            print(f"[partition-init] 新实验从 step {start_step} 开始"
                  f"（旧 ckpt step={ck.get('step', 0)} 不继承）", flush=True)
        else:
            start_step = int(ck.get("step", 0)) + 1
        if _partition_plan is None:
            _rng = ck.get("rng_state")
            if _rng:
                try:
                    torch.random.set_rng_state(_rng["torch"])
                    if _rng.get("cuda") is not None and torch.cuda.is_available():
                        torch.cuda.set_rng_state_all(_rng["cuda"])
                    if _rng.get("python") is not None:
                        random.setstate(_rng["python"])
                    print("[resume] RNG state 已恢复（torch/cuda/python）", flush=True)
                except Exception as _rng_exc:
                    print(f"[resume][warn] RNG 恢复失败，退回 seed 播种: {_rng_exc}",
                          flush=True)
        del ck, ck_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # 释放 ckpt 直载 GPU 占用的临时显存
        print(f"[resume] {args.resume} -> step {start_step}（ck 已释放）", flush=True)
    elif args.resume:
        raise SystemExit(f"[fatal] resume 文件不存在: {args.resume}")

    # 新完整输出头不热启旧 LinearHead；旧头仅保留 key 兼容，显式清零。
    if getattr(model.cfg, "full_gated_head", False):
        with torch.no_grad():
            old = getattr(model, "head", None)
            if old is not None and hasattr(old, "head"):
                old.head.weight.zero_()
                old.head.bias.zero_()
            print("[init] full_gated_head=True：旧 LinearHead 已清零且不参与前向", flush=True)
        with torch.no_grad():
            fh = getattr(model, "full_head", None)
            if fh is not None and hasattr(fh, "alpha"):
                fh.alpha.data.clamp_min_(args.head_alpha_min)
                print(f"[init] full_head.alpha clamp>={args.head_alpha_min:.3f} "
                      f"-> {float(fh.alpha):.4f}", flush=True)
            if fh is not None and hasattr(fh, "out_gain"):
                fh.out_gain.data.clamp_min_(0.08)
                print(f"[init] full_head.out_gain clamp>=0.080 -> "
                      f"{float(fh.out_gain):.4f}", flush=True)
            if fh is not None and args.reset_high_out and hasattr(fh, "high_out"):
                # 旧高流初始化是 high_in/high_out 恒等 + 固定 2x2 高通；它绕开
                # final_proj 的零初始化，σ=1 时几乎复制输入高频。清零 high_out
                # 让高流成为真正的零残差，之后由 x0/hp 损失决定是否长出来。
                fh.high_out.weight.zero_()
                fh.high_out.bias.zero_()
        # 2026-12-03：修复"死门"。这几个门在旧 ckpt 里是 0，续训按 key 加载会把
        # 构造期的非零初始化覆盖回 0，于是整条注入链永久失效：
        #   nasr.out_gate=0        → tanh=0 → scale=0 → 所有 gain 全 0
        #   sds_hwm_bridge.gate=0  → 与零初始化出口构成双零，梯度互相抵消
        # 实测：plan_cond/nasr/spb/sds_hwm_bridge/sr_shared_proj 共 56 个张量
        # 从 step2000 起 bit 级不变。这里做一次显式下限修复并打印。
        with torch.no_grad():
            _nr = getattr(model, "nasr", None)
            if _nr is not None and hasattr(_nr, "out_gate"):
                _ov = float(_nr.out_gate)
                if abs(_ov) < 1e-6:
                    _nr.out_gate.data.fill_(0.1)
                    print("[init] nasr.out_gate 死门修复 0 -> 0.1"
                          "（否则所有注入 gain 恒 0）", flush=True)
                # warmup 用的是 NASR 内部计数器，每个进程从 0 重新数；
                # 续训段只有 150 步 → warm=0.15，实测 gain 只有 7e-5。
                # 全局步号早已远超 warmup，这里显式置 0 表示不再 warmup。
                if int(getattr(_nr, "warmup_steps", 0) or 0) > 0:
                    print(f"[init] nasr.warmup_steps {int(_nr.warmup_steps)} -> 0"
                          "（续训内部计数器每进程归零，warm 恒≈0 会压死注入）",
                          flush=True)
                    _nr.warmup_steps = 0
            _br = getattr(model, "sds_hwm_bridge", None)
            if _br is not None and hasattr(_br, "gate"):
                _bv = float(_br.gate)
                if abs(_bv) < 1e-6:
                    _br.gate.data.fill_(1e-2)
                    print("[init] sds_hwm_bridge.gate 死门修复 0 -> 1e-2"
                          "（出口零初始化 + 门零 = 双零死锁）", flush=True)
                print("[init] full_head.high_out 清零：高流从零残差开始", flush=True)

    if args.resume_state:
        with open(args.resume_state, "r", encoding="utf-8") as f:
            resume_train_state.update(json.load(f))
        print(f"[resume] train_state <- {args.resume_state}", flush=True)

    # 门控参数必须 fp32：bf16 主干的舍入会把 1e-6 级小步长直接抹掉。
    n_gate_fp32 = promote_gate_params_fp32(model)
    print(f"[gate] 门控参数 fp32 化 {n_gate_fp32} 个（主干仍 bf16）", flush=True)

    # 阶段1热启动冻结：方案要求主干原有参数 requires_grad=False，只训内嵌
    # Rezero/频带 Norm/门控 MLP 新增部分。--train-mod-only 比 --freeze-backbone
    # 更严格：连 3200 已有的 final_proj/alpha/out_gain 也全部冻结。
    if args.freeze_backbone or args.train_mod_only:
        mod_prefixes = ("full_head.band_norm.", "full_head.dualact_gate.",
                        "full_head.patch_norm.")
        frozen = 0
        trainable = 0
        for n, p in model.named_parameters():
            if args.train_mod_only:
                ok = n.startswith(mod_prefixes)
            else:
                ok = n.startswith("full_head.")
            p.requires_grad_(ok)
            if ok:
                trainable += p.numel()
            else:
                frozen += p.numel()
        print(f"[freeze] train_mod_only={args.train_mod_only} "
              f"freeze_backbone={args.freeze_backbone} "
              f"trainable={trainable/1e6:.3f}M frozen={frozen/1e6:.3f}M", flush=True)

    # 被诊断开关关闭的新模块不应进入优化器；即使后续 resume 重新设置主干
    # requires_grad，也不能把它们意外复活。结构/state_dict key 仍完整保留。
    fh = getattr(model, "full_head", None)
    if fh is not None and hasattr(fh, "enable_hf_gen"):
        fh.enable_hf_gen = bool(getattr(args, "hf_gen", True)) and (
            "hf_gen" not in set(getattr(args, "full_head_disable", []) or []))
        if not fh.enable_hf_gen:
            for _p in fh.hf_gen.parameters():
                _p.requires_grad_(False)
            print("[hf-gen] disabled; patch high-frequency residual head frozen", flush=True)
    if fh is not None and hasattr(fh, "freeze_disabled_modules"):
        n_disabled = fh.freeze_disabled_modules()
        print(f"[freeze] disabled full_head modules frozen={n_disabled/1e6:.6f}M", flush=True)
        if hasattr(fh, "freeze_dead_modules"):
            n_dead = fh.freeze_dead_modules()
            print(f"[freeze] dead reserved full_head modules frozen={n_dead/1e6:.6f}M "
                  f"audit={fh.parameter_audit()}", flush=True)

    # A1/A3：必须在 freeze_disabled/dead 之后设置，避免 set_band_heads 把
    # 被显式冻结的 final_proj 又解冻；band_mlp 的零初始化保证关闭时恒等。
    model.band_cond_enabled = bool(args.band_cond)
    fh = getattr(model, "full_head", None)
    if fh is not None:
        fh.set_band_heads(bool(args.band_heads), enable_high=bool(args.band_high))
        # 2026-11-26：set_band_heads(enabled=True) 会执行
        # `self.final_proj.requires_grad_(False)`（full_gated_head.py:1009，A3 残差头
        # 设计：base 投影冻结、只让 band 头学残差）。但实测该 base 投影的
        # grad_norm=5.1246 是全模型最大项，冻死后 `--head-final-lr` 组里只有一个
        # requires_grad=False 的张量，日志 `final_proj.w` 20 步恒为 0.0q —— 输出方向
        # 与幅值链完全无法调整，只能靠 band 头 0.05 的残差，模型因此退化成
        # “把幅值缩到 0”（rms 0.61→0.22），MSE 反而比全零预测更差。
        # 因此：显式给 --head-final-lr>0 时解除该冻结（默认 0 保持 A3 原设计）。
        if float(getattr(args, "head_final_lr", 0.0)) > 0.0:
            for _p in fh.final_proj.parameters():
                _p.requires_grad_(True)
            print("[unfreeze] final_proj 解冻（head_final_lr>0）："
                  f"{sum(p.numel() for p in fh.final_proj.parameters())} 参数", flush=True)
        fh.band_head_scale_buf.fill_(float(args.band_head_scale))
        # fusion：freeze_disabled/dead 之后再次确认 bandlr 开关状态（high 保持冻结）。
        if hasattr(fh, "set_band_lr"):
            fh.set_band_lr(bool(args.band_head_lr), enable_high=False)
        if (bool(getattr(args, "reset_bandlr_low_gate", False))
                and getattr(fh, "bandlr", None) is not None):
            with torch.no_grad():
                fh.bandlr.low_gate_logit.fill_(float(args.bandlr_low_gate_init))
            print(f"[bandlr] low_gate_logit reset -> {float(args.bandlr_low_gate_init):.3f} "
                  f"(sigmoid={float(torch.sigmoid(fh.bandlr.low_gate_logit)):.6f})", flush=True)
    # 新增模块参数量实测（契约 §2：≤主干 1%，必须实测不报估算）。
    _fusion_params = {"freqrouter": 0, "bandlr": 0, "semproj": 0, "ldistill": 0}
    for _n, _p in model.named_parameters():
        if _n.startswith("freqrouter."):
            _fusion_params["freqrouter"] += _p.numel()
        elif _n.startswith("full_head.bandlr."):
            _fusion_params["bandlr"] += _p.numel()
        elif _n.startswith("semproj."):
            _fusion_params["semproj"] += _p.numel()
        elif _n.startswith("ldistill."):
            _fusion_params["ldistill"] += _p.numel()
    print(f"[fusion] freq_route={args.freq_route} band_head_lr={args.band_head_lr} "
          f"semantic_proj={args.semantic_proj} latent_distill={args.latent_distill} "
          f"params={_fusion_params}", flush=True)
    print(f"[a1a3] band_cond={args.band_cond} band_heads={args.band_heads} "
          f"band_high={args.band_high} "
          f"v_band_loss={args.v_band_loss:.3f} "
          f"band_cond_lr={args.band_cond_lr:.1e} band_lr={args.band_lr:.1e} "
          f"band_head_scale={args.band_head_scale:.4f}", flush=True)
    print(f"[lr] gate_lr={args.gate_lr:.3e} head_lr={args.head_lr:.3e} "
          f"head_final_lr={args.head_final_lr:.3e} "
          f"band_cond_lr={args.band_cond_lr:.3e} band_lr={args.band_lr:.3e} "
          f"freqrouter_lr=1e-5（固定）", flush=True)

    if start_step > args.until_step:
        raise SystemExit(f"[fatal] resume step={start_step} 已超过 --until-step={args.until_step}")

    total_p, train_p = count_parameters(model)
    print(f"[model] {args.model} params={total_p/1e9:.3f}B trainable={train_p/1e9:.3f}B "
          f"dual_act={getattr(model.cfg,'dual_act',None)} use_moe={getattr(model.cfg,'use_moe',None)}",
          flush=True)
    watch = UpdateWatch(model)

    # bf16 随机舍入 + 选择性 fp32 master（默认关闭，budget=0 时行为逐位不变）
    sr_master = _build_sr_master(model, args)
    _sr_src = sr_master.param_source if (sr_master is not None and sr_master.enabled) else None
    # 2026-12-09 死支路显存优化（默认开、可回滚）：
    # MSP 启用时 dual_sem_head 的 gate_semantic 被强制填 0 且冻结，B 路语义分支
    # 对输出零贡献、梯度恒零，但权重仍注册进 optimizer 吃 state（实测约 88M 参数）。
    # 这里只冻结 B 路（sem_* / norm_s / sem_codebook），保留 A 路 boundary 可训。
    # 回滚：PYRAGATE_FREEZE_DEAD_BRANCH=0（恢复全部参数进 optimizer）。
    _freeze_dead = str(os.environ.get("PYRAGATE_FREEZE_DEAD_BRANCH", "1")).strip().lower() \
        not in ("0", "false", "no", "off")
    _dead_prefixes = ("dual_sem_head.sem_proj", "dual_sem_head.sem_codebook",
                      "dual_sem_head.norm_s", "dual_sem_head.sem_down",
                      "dual_sem_head.sem_attn", "dual_sem_head.sem_up",
                      "dual_sem_head.sem_out")
    if os.environ.get("FREEZE_DUAL") == "1":
        # 旧行为：整体冻结（保留兼容）
        n_fd = 0
        for _n, _p in model.named_parameters():
            if _n.startswith("dual_sem_head.") and _p.requires_grad:
                _p.requires_grad_(False)
                n_fd += _p.numel()
        print(f"[freeze-dual] {n_fd/1e6:.2f}M dual_sem_head params frozen (legacy all)", flush=True)
    elif _freeze_dead and getattr(model, "dual_sem_head", None) is not None:
        # 只对 gate 已冻结为 0 的 B 路动手，避免误伤还活着的 A 路
        _gs = getattr(model.dual_sem_head, "gate_semantic", None)
        if _gs is not None and not _gs.requires_grad and float(_gs.detach().abs().item()) == 0.0:
            n_fd = 0
            for _n, _p in model.named_parameters():
                if _n.startswith(_dead_prefixes) and _p.requires_grad:
                    _p.requires_grad_(False)
                    n_fd += _p.numel()
            print(f"[freeze-dead-branch] {n_fd/1e6:.2f}M dual_sem B-path params frozen "
                  f"(gate_semantic=0, 省 optimizer state; 回滚 PYRAGATE_FREEZE_DEAD_BRANCH=0)", flush=True)
    if args.freeze_param_file:
        # Stage-1 hot-start contract: freeze exactly the new-graph tensors listed
        # by hotstart_1000_to_v3.py (including residual gates).  Exact-name matching
        # avoids freezing shared old-graph tensors by prefix accidents.
        names = [ln.strip() for ln in open(args.freeze_param_file, encoding="utf-8")
                 if ln.strip() and not ln.lstrip().startswith("#")]
        params = dict(model.named_parameters())
        missing = [n for n in names if n not in params]
        n_frozen, n_params = 0, 0
        for n in names:
            p = params.get(n)
            if p is None:
                continue
            p.requires_grad_(False)
            n_frozen += p.numel()
            n_params += 1
        print(f"[freeze-new] file={args.freeze_param_file} names={len(names)} "
              f"matched={n_params} frozen={n_frozen/1e6:.3f}M missing={len(missing)}", flush=True)
        if missing[:8]:
            print(f"[freeze-new][warn] missing-first={missing[:8]}", flush=True)
    # 冻结审计：如果 head/patchify 全冻死，stage1 再久也修不回 patch 均值。
    for _prefix in ("full_head.", "patchify."):
        _tot = _tr = 0
        for _n, _p in model.named_parameters():
            if _n.startswith(_prefix):
                _tot += _p.numel()
                _tr += _p.numel() if _p.requires_grad else 0
        if _tot:
            _pct = 100.0 * _tr / _tot
            print(f"[freeze-audit] {_prefix} total={_tot/1e6:.2f}M "
                  f"trainable={_tr/1e6:.2f}M ({_pct:.1f}%)", flush=True)
            if _tr == 0:
                print(f"[freeze-audit][WARN] {_prefix} 100% frozen；"
                      "patch-mean/固定先验无法在本阶段修复", flush=True)

    # REPA 阶段1/阶段2 开关：repa_proj 骨架权重在 stage1 冻结（不进反传），
    # 到 --repa-unfreeze-step 步号后解冻；参数始终挂在 new_module AdamW 组，
    # 解冻后按 --new-module-lr 更新，与 gate warmup 互不干扰。
    _repa_proj = getattr(model, "repa_proj", None)
    _isara_proj_m = getattr(model, "isara_proj", None)
    _repa_mode = str(getattr(args, "isara_mode", "legacy"))
    # 2026-12-08：repa_proj 默认不再构造（iSARA 模式用 isara_proj，repa_proj 是
    # 死权重）。按模式分别校验，避免删掉后 --repa-weight>0 误崩：
    #   isara 模式 -> 需要 isara_proj；legacy REPA -> 需要 repa_proj(--legacy-repa-proj)。
    if float(args.repa_weight) > 0.0:
        if _repa_mode == "isara" and _isara_proj_m is None:
            raise SystemExit("[fatal] --repa-weight>0 isara 模式但模型无 isara_proj"
                             "（检查 cfg.repa_dim）")
        if _repa_mode != "isara" and _repa_proj is None:
            raise SystemExit("[fatal] --repa-weight>0 legacy REPA 模式但模型无 repa_proj"
                             "（加 --legacy-repa-proj 恢复构造）")
    _repa_active = float(args.repa_weight) > 0.0 and _repa_proj is not None
    if _repa_active:
        _repa_frozen = start_step < int(args.repa_unfreeze_step)
        for _rp in _repa_proj.parameters():
            _rp.requires_grad_(not _repa_frozen)
        _repa_train = sum(p.numel() for p in _repa_proj.parameters() if p.requires_grad)
        print(f"[repa] repa_proj stage={'1-frozen' if _repa_frozen else '2-trainable'} "
              f"params={sum(1 for _ in _repa_proj.parameters())} trainable={_repa_train} "
              f"unfreeze_step={args.repa_unfreeze_step}", flush=True)

    # 2026-12-06：自动续训链必须识别 ckpt 里 gate 优化器状态本身已是 8-bit
    # （bnb AdamW8bit 的 state 含 qmap1/qmap2 或 __bnb_optimizer_quant_state__），
    # 否则 --adamw8bit-gate 续训会被误判为「旧 fp32 动量」而 fail-fast。
    args._resume_gate_state_8bit = False
    if resume_optim_state and not bool(getattr(args, "reset_optim", False)):
        _gst = (resume_optim_state.get("opt_gate") or {}).get("state") or {}
        for _v in _gst.values():
            if isinstance(_v, dict) and (
                    "qmap1" in _v or "qmap2" in _v
                    or "__bnb_optimizer_quant_state__" in _v):
                args._resume_gate_state_8bit = True
                break
        print(f"[resume] gate optimizer state 8-bit={args._resume_gate_state_8bit}",
              flush=True)

    # 2026-12-08 DPL 旁挂 Shadow 学习：独立参数/优化器，跟随主线每步从 enc hidden
    # （detach）学结构残差，不进正式输出、不污染主干梯度。默认开，--no-dpl-shadow
    # 或 PYRAGATE_DPL_SHADOW=0 回滚为零开销 no-op。
    global _DPL_SHADOW
    _DPL_SHADOW = None
    if bool(getattr(args, "dpl_shadow", True)):
        try:
            try:
                from dpl_shadow import DPLShadow, DPLShadowConfig
            except ImportError:
                from .dpl_shadow import DPLShadow, DPLShadowConfig
            # enc grid = (T//pt, H//ph, W//pw)；4b5sds patch=(1,2,2) → (4,14,24)
            _pt = tuple(getattr(model.cfg, "patch_size", (1, 2, 2)) or (1, 2, 2))
            _dpl_grid = (max(1, int(args.T) // max(1, _pt[0])),
                         max(1, int(args.H) // max(1, _pt[1])),
                         max(1, int(args.W) // max(1, _pt[2])))
            _dsc = DPLShadowConfig(dim=int(model.cfg.dim), grid=_dpl_grid,
                                   lr=float(getattr(args, "dpl_shadow_lr", 3e-4)),
                                   log_every=int(args.log_every or 10),
                                   act=bool(getattr(args, "dpl_act", True)),
                                   act_lam_var=float(getattr(args, "dpl_act_lam_var", 0.05)),
                                   act_lam_cov=float(getattr(args, "dpl_act_lam_cov", 0.05)),
                                   act_lam_orth=float(getattr(args, "dpl_act_lam_orth", 0.01)),
                                   act_rho_max=float(getattr(args, "dpl_act_rho_max", 0.9)))
            # dtype 用主干 bf16：DPL 参数显存减半（156MB→78MB），避免 4B 主干
            # 已占满时 DPL 挤爆显存；step() 已按参数 dtype 自动转换输入。
            _DPL_SHADOW = DPLShadow(_dsc, device=device, dtype=dtype)
            print(f"[dpl-shadow] 旁挂已启用 dim={_dsc.dim} grid={_dpl_grid} "
                  f"lr={_dsc.lr} output_connected=False backbone_grad=False "
                  f"groups={_dsc.groups} ACT={_dsc.act} "
                  f"act_lam={_dsc.act_lam_var}/{_dsc.act_lam_cov}/{_dsc.act_lam_orth} "
                  f"rho_max={_dsc.act_rho_max}", flush=True)
        except Exception as _dpl_init_err:
            print(f"[dpl-shadow][warn] 初始化失败，主线继续（零影响）: "
                  f"{_dpl_init_err}", flush=True)
    else:
        print("[dpl-shadow] 已关闭（--no-dpl-shadow）：零开销 no-op", flush=True)

    opt, opt_gate = make_optimizers(model, args, param_source=_sr_src)
    _SAVE_OPTIM.clear()
    _SAVE_OPTIM.update({"opt": opt, "opt_gate": opt_gate})
    if resume_optim_state:
        if args.reset_optim:
            print("[resume][warn] --reset-optim：丢弃旧 optimizer_state，"
                  "A1/A3 新架构从零动量开始", flush=True)
            resume_optim_state = {}
        _is_a8bit_main = hasattr(opt, "quantize") and getattr(opt, "quantize", False)
        for name, obj in (("opt", opt), ("opt_gate", opt_gate)):
            st = resume_optim_state.get(name)
            if obj is None or not st:
                continue
            if name == "opt" and _is_a8bit_main:
                # 2026-12-09：原生 Adafactor 的 state 键(row_var/col_var)与
                # Adafactor8Bit(row_var_q/scale/min_log...) 完全不同，格式不兼容。
                # 首次切换/续训都丢弃旧 opt state（从零动量起步），避免错位；
                # 8bit 自己的 ckpt 靠 state 里有 row_var_q 识别，仍正常继承。
                _saved_state = (st.get("state") or {})
                _sample = next(iter(_saved_state.values()), {}) if _saved_state else {}
                _legacy_keys = {"row_var", "col_var"}
                if _sample and _legacy_keys & set(_sample.keys()):
                    print("[resume][warn] 检测到原生 Adafactor state → 切 Adafactor8Bit，"
                          "格式不兼容，丢弃旧 opt 动量从零起步", flush=True)
                    continue
            try:
                saved_names = resume_optim_names.get(name)
                if saved_names:
                    now_names = _optimizer_param_names(model, obj)
                    if saved_names != now_names:
                        # 2026-12-02：优先尝试**按参数名**重映射。
                        # 纯插入零初始化分支（HGM mix / GRN 等）时能保住既有动量，
                        # 新参数从零状态开始；判定不安全（有删除/重排/跨组迁移）
                        # 时返回 None，落到下面的布局迁移 / fatal 分支。
                        _remap = _remap_optim_state_by_name(obj, st, saved_names,
                                                            now_names)
                        if _remap is not None:
                            _st2, _hit, _miss = _remap
                            print(f"[resume][ok] optimizer {name} 参数集合纯扩展，"
                                  f"按名重映射动量：继承 {_hit} 项，"
                                  f"新增 {_miss} 项零状态", flush=True)
                            obj.load_state_dict(_st2)
                            continue
                        # 2026-11-25：head_final 从 Adafactor 迁到 opt_gate 的
                        # 第二组，旧 ckpt 的 opt_gate 只有一组 gate，旧 opt 里
                        # 则含 head_final 组。这里只允许这一种布局迁移，丢弃
                        # 旧动量；其余任何参数顺序变化仍然 fatal。
                        layout_migrated = False
                        _mig_reason = ""
                        if name == "opt":
                            old_has_final = any(
                                "full_head.final_proj.weight" in g for g in saved_names)
                            new_has_final = any(
                                "full_head.final_proj.weight" in g for g in now_names)
                            layout_migrated = old_has_final and not new_has_final
                            _mig_reason = "head_final 迁出 main 组" if layout_migrated else ""
                            # v3.2：text_cross/sigma_adapter 等从旧 main 组
                            # 迁到 new_module AdamW 组，主优化器参数名必然变化。
                            if not layout_migrated and opt_gate is not None:
                                layout_migrated = any(
                                    g.get("new_module_group")
                                    for g in opt_gate.param_groups)
                                if layout_migrated:
                                    _mig_reason = "new_module_group 迁移"
                        elif name == "opt_gate":
                            layout_migrated = any(
                                g.get("head_final_group") or g.get("new_module_group")
                                for g in obj.param_groups)
                            if layout_migrated:
                                _mig_reason = "head_final/new_module 组迁移"
                        if layout_migrated:
                            print(f"[resume][warn] optimizer {name} 组布局变化"
                                  f"（{_mig_reason or 'head_final/new_module -> AdamW'}），"
                                  f"saved_groups={len(saved_names)} "
                                  f"now_groups={len(now_names)}，跳过旧动量", flush=True)
                            continue
                        n = min(len(saved_names), len(now_names))
                        first = next((i for i in range(n)
                                      if saved_names[i] != now_names[i]), n)
                        raise SystemExit(
                            f"[fatal] optimizer {name} 参数顺序变化，第 {first} 组不一致；"
                            "继续 load_state_dict 会让二阶矩/动量错位。"
                            "请恢复模块注册顺序，或从 step1 重训。")
                obj.load_state_dict(st)
                print(f"[resume] optimizer_state <- {name} "
                      f"groups={len(st.get('param_groups', []))} "
                      f"state={len(st.get('state', {}))}", flush=True)
            except Exception as e:
                print(f"[resume][warn] optimizer_state {name} 不兼容，"
                      f"保留新动量：{e}", flush=True)
        # 2026-11-25 修复：load_state_dict 会连同 param_groups 的 lr/weight_decay
        # 一起恢复。旧 ckpt 的 head 组 lr=0 会把 CLI 的 --head-lr 静默覆盖，
        # 导致“解冻 Head”实际仍冻结、训练轨迹与上一轮逐位相同。
        for g in opt.param_groups:
            if g.get("head_group"):
                old_lr = float(g.get("lr", 0.0))
                g["lr"] = float(args.head_lr)
                g["weight_decay"] = (0.0 if g.get("head_final_group")
                                     else float(args.head_wd))
                if old_lr != float(args.head_lr):
                    print(f"[resume] head_group lr {old_lr:.2e} -> "
                          f"{float(args.head_lr):.2e}（以 CLI 为准）", flush=True)
        # 2026-11-30 R2：head_final 组在 opt_gate 里，上面的 opt.param_groups
        # 循环遍历不到。旧 ckpt 恢复的 lr=0 会在调度覆盖之前就把 audit 打成
        # FATAL；这里同样以 CLI --head-final-lr 为准恢复（不丢动量）。
        if opt_gate is not None:
            for g in opt_gate.param_groups:
                if g.get("head_final_group"):
                    old_lr = float(g.get("lr", 0.0))
                    g["lr"] = float(getattr(args, "head_final_lr", 0.0))
                    if old_lr != g["lr"]:
                        print(f"[resume] head_final_group lr {old_lr:.2e} -> "
                              f"{g['lr']:.2e}（以 CLI 为准，R2）", flush=True)
    else:
        print("[resume] optimizer_state 缺失（旧 ckpt）：动量从零开始，"
              "从本节点起的新 ckpt 会保存", flush=True)
    opt_audit = audit_optimizer_coverage(
        model, opt, opt_gate, param_source=_sr_src,
        confirm_frozen_head_final=bool(getattr(
            args, "confirm_frozen_head_final", False)))
    print(f"[opt-audit] {opt_audit}", flush=True)

    # --- 2026-11-26: 可选 ds1 每批统计落盘 + 可选 q/step 探针（默认全关）---
    # 注：既有 --data-gate-report / --data-gate-report-ds1 仍是门禁分组 JSON 输入；
    # 本处每批统计落盘走独立的 --data-gate-report-dir，避免两套语义撞名。
    _report_dir = str(getattr(args, "data_gate_report_dir", "") or "").strip()
    data_reporter = DataGateBatchReporter(_report_dir) if _report_dir else None
    if data_reporter is not None:
        print(f"[data-gate-report] ds1 每批统计 -> {data_reporter.dir} "
              f"(rollup 每 {data_reporter.rollup_every} 批)", flush=True)
        import atexit as _atexit
        _atexit.register(data_reporter.close)
    _probe_dir = str(getattr(args, "probe_qlog", "") or "").strip()
    probe_log = ProbeQLog(_probe_dir) if _probe_dir else None
    if probe_log is not None:
        print(f"[probe-qlog] q/step 遥测 -> {probe_log.dir}", flush=True)
        import atexit as _atexit2
        _atexit2.register(probe_log.close)

    _f5_done = False
    _did_swap = False
    if args.freeze_spectral_after > 0 and start_step > args.freeze_spectral_after:
        n = freeze_spectral_power_iteration(model)
        print(f"[init] F5 resume 启动即冻结 {n} 处谱范数幂迭代", flush=True)
        _f5_done = True

    _buf = {"t_emb": None, "text_emb": None}
    try:
        probe = (data.get("ds1") or [None])[0]
        _B0 = 1
        _buf["t_emb"] = torch.empty(_B0, args.t_dim, device=device, dtype=dtype)
        _buf["text_emb"] = torch.empty(_B0, args.cond_dim, device=device, dtype=dtype)
        print("[opt] 条件张量已预分配", flush=True)
    except Exception as e:
        print(f"[opt] 预分配跳过：{e}", flush=True)

    print(f"[uscc] ast_from_prompt={bool(getattr(args, 'uscc_ast_from_prompt', False))} "
          f"uscc_enabled={bool(getattr(args, 'uscc', True))} "
          f"uscc_trainable={bool(getattr(args, 'uscc_trainable', False))} "
          f"text_dir={bool(getattr(args, 'text_emb_dir', ''))}", flush=True)
    print(f"[sdsx-aux] structure={bool(getattr(args, 'structure_loss', True))}"
          f"(w={float(getattr(args, 'structure_weight', 0.05))}) "
          f"causal={bool(getattr(args, 'causal_loss', True))}"
          f"(w={float(getattr(args, 'causal_weight', 0.05))}) "
          f"redundancy={bool(getattr(args, 'redundancy_loss', True))}"
          f"(w={float(getattr(args, 'redundancy_weight', 0.02))}) "
          f"target=x0-derived-proxy", flush=True)
    # 2026-12-06 定、12-10 改称：ISARA-GAP 五组件实际启用状态（默认全开，显式可关）。
    print(f"[text-route] default=null(zero-token+all-true-mask) "
          f"text_dropout={float(getattr(args, 'text_dropout', 0.0))} "
          f"text_emb_dir={bool(getattr(args, 'text_emb_dir', ''))} "
          f"text_token_dir={bool(getattr(args, 'text_token_dir', ''))} "
          f"(缺失缓存仍 hard-fail；null 样本 _text_valid=0 不贡献文本对齐 loss)", flush=True)
    # 2026-12-10 用户亲订：对外称呼统一用 isara-gap（不再叫 isara-bsa）。
    # 五组件各自状态一行打全，避免靠单行标签推断是否启用：
    #   ISARA主 / SARA-lite / BSA / CREPA / GAP(代码模块 gpa_policy=生成路径代理对齐)
    _gap_path = os.environ.get('ISARA_ALIGN_PATH', 'forward')
    print(f"[isara-gap] "
          f"isara={args.isara_mode} "
          f"sara_lite={args.isara_mode == 'isara'} "
          f"bsa_backend={os.environ.get('PYRAGATE_ATTN_BACKEND', 'full')} "
          f"bsa_adaptive={os.environ.get('PYRAGATE_BSA_ADAPTIVE', '1')} "
          f"crepa_w={os.environ.get('ISARA_CREPA_WEIGHT', '0')} "
          f"gap_path={_gap_path} "
          f"gap_sigma_max={os.environ.get('ISARA_PROXY_SIGMA_MAX', '0.3')} "
          f"gap_mix={os.environ.get('ISARA_PROXY_MIX', '0.5')} "
          f"(回滚: --isara-mode legacy / PYRAGATE_ATTN_BACKEND=full / "
          f"ISARA_CREPA_WEIGHT=0 / ISARA_ALIGN_PATH=forward)", flush=True)
    _ebm_w_startup = (0.0 if getattr(args, "no_helios_ebm_energy", False)
                      else float(getattr(args, "helios_ebm_energy_weight", 0.02)))
    print(f"[ebm-energy] enabled={_ebm_w_startup > 0} w={_ebm_w_startup:g} "
          f"(2026-12-07 接线修复：_last_ebm_aux 此前只写不读；"
          f"关闭: --no-helios-ebm-energy / --helios-ebm-energy-weight 0)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "stage_ckpts"), exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    running, best_loss, n_done, zero_running = 0.0, float("inf"), 0, 0.0
    n_applied, running_applied = 0, 0.0
    # 2026-11-23 修复：旧实现用 step+micro 取样本，导致相邻两步重复同一条素材
    # （step1 取 1,2；step2 取 2,3），2644 步只覆盖 1/3 数据池。改为全局样本游标，
    # 每 micro 严格前进 1 条，5288 个样本 = 13f 3966/1983=2.00 遍、9f 1322/700=1.89 遍。
    # 2026-11-23 修复：旧实现 resume 时把 sample_cursor 归零，导致每次续训都
    # 重新喂前缀，前面的源被反复喂、后面的源饿死。默认按全局步号估算，
    # 多次 resume 时用 --resume-sample-cursor 显式给累计游标。
    if args.resume_sample_cursor >= 0:
        sample_cursor = int(args.resume_sample_cursor)
    elif args.resume and resume_train_state.get("sample_cursor") is not None:
        sample_cursor = max(0, int(resume_train_state["sample_cursor"]))
    elif args.resume:
        # 每步消费 accum × micro_batch 个样本；漏掉 micro_batch 会让续跑重复喂数据
        sample_cursor = max(0, (start_step - 1) * max(1, args.accum)
                            * max(1, int(getattr(args, "micro_batch", 1) or 1)))
    else:
        sample_cursor = 0
    # 2026-12-02 双先验：仅 opt-in 构造，关闭时无任何 RNG/文件副作用。
    _dual_prior = bool(getattr(args, "dual_prior", False))
    _task_sampler = None
    _task_stats = None
    _partial_sidecar = None
    if _dual_prior:
        from dual_prior_tasks import TaskSampler, TaskStats, assert_isolated_model
        from partial_sidecar import PartialSidecar
        assert_isolated_model(model)   # 未隔离条件支路 fail-closed
        _task_sampler = TaskSampler(
            seed=int(args.dual_prior_seed), weights=tuple(int(w) for w in args.dual_prior_weights))
        _task_stats = TaskStats()
        if not args.partial_sidecar:
            raise ValueError("--dual-prior 需要 --partial-sidecar（方案 B：池化文本指针）")
        _partial_sidecar = PartialSidecar.load(args.partial_sidecar, strict_paths=False)
        print(f"[dual-prior] on seed={args.dual_prior_seed} weights={_task_sampler.weights} "
              f"sidecar={args.partial_sidecar}", flush=True)
    # 2026-12-10 STIV：默认开、独立回滚。任务采样用独立 hash 域，不消耗训练 RNG。
    # ★必须在 main() 作用域内导入（_load_runtime() 里那次导入到不了这里）。
    from stiv_unified import (
        stiv_enabled as _stiv_enabled, StivTask as _StivTask,
        StivTaskSampler as _StivTaskSampler,
        apply_first_frame_replacement as _stiv_replace_first,
        make_stiv_frame_valid as _stiv_frame_mask,
        force_i2v_no_text as _stiv_no_text,
    )
    _stiv_on = bool(getattr(args, "stiv", True)) and _stiv_enabled()
    _stiv_sampler = None
    _stiv_counts = {t.value: 0 for t in _StivTask} if _stiv_on else None
    if _stiv_on:
        try:
            _sw = tuple(int(x) for x in str(args.stiv_task_weights).split(","))
        except Exception:
            _sw = (50, 40, 10)
        if len(_sw) != 3:
            raise ValueError(f"--stiv-task-weights 需三个整数, 得到 {args.stiv_task_weights}")
        _stiv_sampler = _StivTaskSampler(
            seed=int(getattr(args, "seed", 0) or 0) + 9173, weights=_sw)
        print(f"[stiv] on weights={_sw} image_dropout="
              f"{float(getattr(args, 'stiv_image_dropout', 0.05)):.3f} "
              f"rollback=--no-stiv/PYRAGATE_STIV=0", flush=True)
    else:
        print("[stiv] off (旧单任务路径, 首帧不替换且全帧 loss)", flush=True)
    # 三项辅助损失：延迟 import（dry-run 不碰 torch），默认开，显式 --no-*-loss 可关。
    from sdsx.losses import (structure_gradient_loss, causal_loss,
                             redundancy_loss,
                             structure_gradient_cauchy_loss,
                             second_order_diff_loss)  # noqa: E402
    running = float(resume_train_state.get("running", 0.0))
    best_loss = float(resume_train_state.get("best_loss", float("inf")))
    n_done = int(resume_train_state.get("n_done", 0))
    zero_running = float(resume_train_state.get("zero_running", 0.0))
    # 旧 ckpt 没有 applied 字段：以前没有 skip，n_done 就是 applied 数。
    n_applied = int(resume_train_state.get("n_applied", n_done))
    # 2026-12-08 warmup 步数同源修复：记录 resume 起点的有效更新数，
    # ramp 用 (n_applied - _applied_at_start) 而不是名义步，skip 不推进。
    _applied_at_start = int(n_applied)
    running_applied = float(resume_train_state.get("running_applied", running))
    if n_done > 0:
        print(f"[resume] train_state: cursor={sample_cursor} n_done={n_done} "
              f"n_applied={n_applied} avg={running/n_done:.5f} "
              f"opt_avg={running_applied/max(1,n_applied):.5f} "
              f"zero_avg={zero_running/n_done:.5f} best={best_loss:.5f}", flush=True)
        # 2026-12-08 全量审计：warmup 实际状态启动可见（默认开、可回滚）。
        print(f"[resume-warmup] LR_RESUME_WARMUP={int(os.environ.get('LR_RESUME_WARMUP','0') or 0)} "
              f"counter={'named_steps(rollback)' if str(os.environ.get('LR_RESUME_WARMUP_NAMED_STEPS','0')).strip() in ('1','true','yes','on') else 'n_applied(fixed)'} "
              f"groups_ramp={'ON' if str(os.environ.get('LR_RESUME_WARMUP_GROUPS','1')).strip().lower() not in ('0','false','no','off') else 'OFF(rollback)'} "
              f"_applied_at_start={_applied_at_start}", flush=True)
    # 常驻模式禁用周期退出：进程内常驻本来就保持模型常驻，周期 sys.exit(43)
    # 会打断驻留（且重启就要重新加载模型，违背常驻初衷）。--no-resident 下不变。
    if getattr(args, "resident", False) and args.cycle_steps > 0:
        print(f"[resident] 忽略 --cycle-steps={args.cycle_steps}（常驻模式不周期退出）",
              flush=True)
        args.cycle_steps = 0
    cycle_end = (start_step - 1 + args.cycle_steps) if args.cycle_steps > 0 else args.steps + 1
    print(f"[data] sample_cursor={sample_cursor} (start_step={start_step}, accum={args.accum})",
          flush=True)

    # 每素材最多 N 遍：全阶段硬门禁（ds1 自监督 / ds2 蒸馏 / ds3 / ds4 都管）
    sampler = None
    samplers = {}
    _max_passes = int(getattr(args, "max_sample_passes", 0) or 0)
    if _max_passes > 0:
        try:
            from .sample_budget import PassLimitedSampler, load_ledger
        except Exception:
            from sample_budget import PassLimitedSampler, load_ledger
        _assume = int(getattr(args, "assume_history_passes", 1) or 0)
        for _key in ("ds1", "ds2", "ds3", "ds4"):
            # ds2 走显式场景×σ分组调度时，不用普通 PassLimitedSampler 发牌，
            # 否则两条账本会各自记一遍遍数，并且普通 sampler 会先耗尽而误杀。
            if _key == "ds2" and getattr(args, "group_manifest", ""):
                continue
            _files = data.get(_key)
            if not _files:
                continue
            if _key == "ds2":
                _lp = os.path.abspath(getattr(args, "usage_ledger", "") or
                                      "outputs/sample_usage_ledger.json")
            elif _key == "ds1" and getattr(args, "ds1_ledger", ""):
                # 从头一遍：用新账本路径，不碰历史 ds1 账本
                _lp = os.path.abspath(args.ds1_ledger)
            else:
                _lp = os.path.abspath(f"outputs/sample_usage_ledger_{_key}.json")
            _fresh = not os.path.isfile(_lp)
            _counts = load_ledger(_lp, _files, _max_passes)
            if _fresh and _assume > 0:
                # ds1/ds3/ds4 的历史遍数没有逐文件重建，按保守假设预置，避免变相放宽
                for _n in list(_counts.keys()):
                    _counts[_n] = min(_assume, _max_passes - 1)
                print(f"[data-budget] {_key} 无历史账本，按 assume_history_passes={_assume} 保守预置",
                      flush=True)
            _s = PassLimitedSampler(_files, _counts, _max_passes,
                                    seed=int(getattr(args, "shuffle_seed", 11) or 11),
                                    ledger_path=_lp, save_every=50,
                                    dataset=os.path.basename(os.path.normpath(getattr(args, _key))),
                                    save_on_init=_fresh)
            print(_s.summary(), flush=True)
            if _s.remaining_budget() <= 0:
                raise SystemExit(f"[data-budget][fatal] {_key} 起始即无可用样本（全部达上限），拒绝开训。")
            samplers[_key] = _s

        # 显式场景配额（P0-5）：ds2 由 GroupRoundRobinScheduler 发牌。
        # 仍沿用 max_passes 硬上限，不回绕复用；只是把"发哪一条"从全局随机
        # 换成 场景×σ带 组间轮转 + 可选 scene_quota。
        if getattr(args, "group_manifest", ""):
            _tools_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools"))
            if _tools_dir not in sys.path:
                sys.path.insert(0, _tools_dir)
            from sample_scheduler_group import GroupRoundRobinScheduler, parse_scene_quota
            _gm_path = os.path.abspath(args.group_manifest)
            with open(_gm_path, "r", encoding="utf-8") as _fh:
                _gm = json.load(_fh)
            _groups = _gm.get("groups") or []
            if not _groups:
                raise SystemExit("[group-scheduler][fatal] 场景分组清单为空")
            _all_names = sorted({f for g in _groups for f in (g.get("samples") or [])})
            _ds2_dir = os.path.abspath(getattr(args, "ds2", "") or "")
            _by_name = {os.path.basename(f): f for f in list_pt(_ds2_dir)}
            _missing = [n for n in _all_names if n not in _by_name]
            if _missing:
                raise SystemExit(f"[group-scheduler][fatal] 清单有 {len(_missing)} 条不在 ds2: "
                                 f"{_missing[:5]}")
            _glp = os.path.abspath(getattr(args, "group_usage_ledger", "") or
                                   os.path.join(os.path.dirname(_gm_path), "usage_ledger_group.json"))
            _gcounts = load_ledger(_glp, _all_names, _max_passes)
            _gs = GroupRoundRobinScheduler(
                _groups, _gcounts, _max_passes,
                seed=int(getattr(args, "shuffle_seed", 11) or 11),
                ledger_path=_glp, save_every=50,
                resume_cursor=int(getattr(args, "resume_sample_cursor", -1)),
                scene_quota=parse_scene_quota(getattr(args, "scene_quota", "") or ""))

            class _GroupSamplerAdapter:
                def __init__(self, sched, by_name):
                    self.sched = sched
                    self.by_name = by_name

                def next_file(self):
                    _rec = self.sched.next_file()
                    _name = _rec["file"] if isinstance(_rec, dict) else _rec
                    _path = self.by_name.get(str(_name))
                    if _path is None:
                        raise SystemExit(f"[group-scheduler][fatal] 发牌文件 {_name} 不在 ds2")
                    return _path

                def summary(self):
                    return "[group-scheduler] " + self.sched.summary()

                def remaining_budget(self):
                    return self.sched.remaining_budget()

                def save(self):
                    self.sched.save()

            samplers["ds2"] = _GroupSamplerAdapter(_gs, _by_name)
            print(samplers["ds2"].summary(), flush=True)
            if samplers["ds2"].remaining_budget() <= 0:
                raise SystemExit("[group-scheduler][fatal] 分组池起始即无可用样本，拒绝开训。")

        import atexit
        for _s in samplers.values():
            atexit.register(_s.save)
        sampler = samplers.get("ds2")



    if args.ema_decay > 0:
        _ema_init(model, args.ema_decay)

    # v3.2 new-path gates: only explicit residual_gate / style out_gate.  Stage-2
    # linear warmup keeps step-0 output identical to the old backbone and does
    # not touch legacy gates such as skips.alpha/full_head.alpha.
    _new_gate_params = [
        (n, p) for n, p in model.named_parameters()
        if n.endswith(".residual_gate") or n.endswith("style_encoder.out_gate")
    ]
    _new_gate_start = int(args.new_gate_start) if int(args.new_gate_start) > 0 else start_step
    if args.new_gate_warmup > 0 and _new_gate_params:
        print(f"[new-gate] warmup={args.new_gate_warmup} start={_new_gate_start} "
              f"target={args.new_gate_target:g} params={len(_new_gate_params)}", flush=True)
    else:
        _new_gate_params = []
    _repa_unfrozen = not _repa_active or start_step >= int(args.repa_unfreeze_step)

    # 常驻模式：用动态 step 源替代固定 range，循环体逻辑（含所有 continue/break）零改动。
    _resident_ctl = args.resident_ctl or os.path.join(args.out, "resident_control.json")
    _step_stream = ResidentStepStream(
        start_step=start_step, until_step=args.until_step, cap_step=args.steps,
        ctl_path=_resident_ctl, poll_sec=args.resident_poll,
        enabled=getattr(args, "resident", False), args=args)
    os.makedirs(os.path.dirname(_resident_ctl) or ".", exist_ok=True)
    if not os.path.exists(_resident_ctl):
        with open(_resident_ctl, "w", encoding="utf-8") as _f:
            json.dump({"target_step": int(args.until_step), "add_steps": 0,
                       "stop": False, "note": "resident control; edit target_step/add_steps/stop"},
                      _f, ensure_ascii=False, indent=2)

    print(f"[run] step {start_step}..{args.until_step}，"
          f"阶段末存档={sorted(STAGE_ENDS)}", flush=True)

    # 速度监控（用户 2026-12-01 硬规则）：
    #   冷启动前 3 步不计入、不汇报；稳定段用 5 步滑窗，目标 2-3 s/step；
    #   均值 > 3.0 s/step 打印 [SPEED-ALERT] 供汇报，至少间隔 10 步避免刷屏。
    _speed_win = deque(maxlen=5)
    _SPEED_WARMUP = 3
    _SPEED_LIMIT = 3.0
    # 2026-12-10: Adafactor8Bit 批量 factored 更新（opt.step 100% CPU 派发瓶颈）
    # 默认开；PYRAGATE_A8BATCH=0 回滚到库原 step()。仅对 Adafactor8Bit 生效。
    try:
        from a8bit_fast import (fast_step as _a8_fast_step,
                                batched_enabled as _a8_batch_enabled)
    except ImportError:
        try:
            from .a8bit_fast import (fast_step as _a8_fast_step,
                                     batched_enabled as _a8_batch_enabled)
        except ImportError:
            _a8_fast_step = None
            _a8_batch_enabled = lambda: False
    print(f"[a8batch] available={_a8_fast_step is not None} "
          f"enabled={bool(_a8_batch_enabled())} "
          "(回滚 PYRAGATE_A8BATCH=0；逐位 A/B 见 tools/verify_a8bit_fast_light.py)",
          flush=True)

    # 2026-12-10 用户要求：把 X3D 接到训练端。
    # 边界（代码实证）：值复用会 detach 断梯度（dpl_x.py:188/419、scf.py:177-182），
    # 所以训练端只接身份校验/σ 桶统计，绝不取缓存值、绝不 write(pred)。
    # 默认开；PYRAGATE_X3D_TRAIN=0 回滚。
    _x3d_train = None
    # 导入必须放在 main() 作用域（与使用点同函数），否则 Python 会把它
    # 当成局部名而抛 UnboundLocalError —— STIV 已踩过同一个坑。
    from x3d_train import build_x3d_train as _build_x3d_train
    try:
        _x3d_train = _build_x3d_train(
            total_steps=int(getattr(args, "steps", 0) or 0),
            prompt="", weight_version=f"step{start_step}")
        print(f"[x3d-train] {_x3d_train.summary()}", flush=True)
        print("[x3d-train] 训练端只做身份/σ桶统计，不复用缓存值、不写 pred；"
              "回滚 PYRAGATE_X3D_TRAIN=0", flush=True)
    except Exception as _x3e:
        print(f"[x3d-train][warn] 构造失败，训练继续（不影响 loss/梯度）: {_x3e}",
              flush=True)

    # 2026-12-10 修复「从头训练 optimizer 全程空转」：
    # 新配方 x0hp=0.5 在零初始化阶段量级 ~1e4，gnorm 1e3 >> 固定阈值 15，
    # 于是每步都 skip，权重永不更新，永远等不到 gnorm 自己降下来。
    # 实测（唯一变量 gnorm-skip=0，同 ckpt/数据/账本）：apply 6 步后 loss
    # 7021→2.98、gnorm 871→1.774；而 skip 臂 1~5 步 applied=0。
    # 默认：从头训练前 10 个 optimizer step 允许更新（clip 仍为 1.0，
    # 方向仍受 sanitize 保护），第 11 步起恢复原来的尖峰跳过。
    # 续训不受影响（resume 时保持原守卫）。
    # 回滚：PYRAGATE_GNORM_SKIP_WARMUP=0 → 完全恢复旧行为。
    _gn_warmup_steps = int(os.environ.get("PYRAGATE_GNORM_SKIP_WARMUP", "10"))
    _gn_warmup_active = (_gn_warmup_steps > 0 and not bool(getattr(args, "resume", "")))
    # 第二道：尺度无关的尖峰判据。新配方 x0hp=0.5 让 loss/gnorm 基线从 ~1
    # 抬到 ~1e4/1e3，绝对阈值 15 变成"永远触发"。改为同时要求
    #   gnorm > gnorm_skip 且 gnorm > RATIO_CAP × loss
    # 才跳过；正常训练 gnorm/loss ~0.01~0.03，爆炸时比值 1e16 仍能拦住。
    # 回滚 PYRAGATE_GNORM_RATIO_CAP=0 → 只看旧绝对阈值。
    _gn_ratio_cap = float(os.environ.get("PYRAGATE_GNORM_RATIO_CAP", "10.0"))
    print(f"[gnorm-skip-warmup] enabled={_gn_warmup_active} "
          f"steps={_gn_warmup_steps if _gn_warmup_active else 0} "
          f"threshold={float(getattr(args, 'gnorm_skip', 0.0))} "
          f"ratio_cap={_gn_ratio_cap} "
          "(回滚 PYRAGATE_GNORM_SKIP_WARMUP=0 + PYRAGATE_GNORM_RATIO_CAP=0；"
          "续训不启用 warmup)", flush=True)

    # 2026-12-10 论文「梯度直接用完即释放 / Gradient Release」安全落地：
    # 不改 clip_grad_norm_=1.0 的全局语义、不改 Loss、不改 optimizer 更新次数，
    # 只在 optimizer.step + sr_master.push + gate.step 全部消费完梯度后立刻
    # zero_grad(set_to_none=True)。等价于下一轮 micro 开头的清零，但让 3.79GB
    # bf16 grad 在 step 之后不再常驻 → 常驻与 opt 段峰值同时下降。
    # 回滚 PYRAGATE_GRAD_RELEASE=0。
    _grad_release = str(os.environ.get("PYRAGATE_GRAD_RELEASE", "1")).strip().lower() \
        not in ("0", "false", "no", "off")
    print(f"[grad-release] enabled={_grad_release} "
          "(优化器消费完即 zero_grad(set_to_none=True)；回滚 PYRAGATE_GRAD_RELEASE=0)",
          flush=True)

    _last_speed_alert_step = -10
    _speed_stats = {"n": 0, "sum": 0.0, "max": 0.0, "alerts": 0}
    _last_step_dur = 0.0
    # 2026-12-09：8bit 二阶矩安全阀的零同步计数器 [修复块数, 抬升块数]。
    # 延迟到首次使用时按当前 CUDA 设备创建（避免无 GPU/CPU 路径报错）。
    _a8_cnt = None

    # 2026-12-06：诊断防线一次性化。逐参数 D2H 同步是本机步速瓶颈
    # （GSTEP_PROBE=1 时约 3300 次阻塞同步/step，把 2-3s 拖到 15-17s）。
    # 每次拉起只在首个 micro 跑一次**逐参数 D2H 探针**（GSTEP_PROBE）；
    # 但轻量 GRAD_BARRIER（逐张量 .float() 物化 + 单次合并 D2H）必须每 micro
    # 常驻，连同每 micro 一次 torch.cuda.synchronize()：历史 4 次受控实验
    # 证明去掉会让 ROCm bf16 异步竞态在 step20~150 冲出 inf（r3 step26
    # gnorm=inf、r4 step116 pred 变 nan 两次实证），而它们合计约 1~2ms/step。
    _DIAG_ONCE = {"probe": False, "barrier": False}
    if (os.environ.get("GSTEP_PROBE") == "1"
            or os.environ.get("GRAD_BARRIER", "0") == "1"):
        print("[diag-once] 逐参数 D2H 探针只在首步执行一次；"
              "轻量梯度屏障 + 每 micro device synchronize 常驻（防 bf16 竞态）",
              flush=True)

    # 2026-12-07 加速统一接入：默认开、可回滚、失败自动回退 eager。
    # 放在所有诊断改参 / EMA 初始化 / resume 加载之后，避免编译后再改参数触发重编译。
    # STIV 已在 main() 顶部导入一次；此处不再重复 import
    # （重复 import 会让 Python 把 _stiv_enabled 视为局部变量，
    #   导致 5140 行首次使用时 UnboundLocalError）。
    from speed_compile import maybe_compile as _maybe_compile
    from speed_compile import env_enabled as _compile_env_enabled
    model, _speed_compile_applied = _maybe_compile(
        model,
        enabled=bool(getattr(args, "torch_compile", True)) and _compile_env_enabled(),
        mode=str(getattr(args, "compile_mode", "default")),
        tag="train",
    )
    args._speed_compile_applied = bool(_speed_compile_applied)

    try:
        # 高σ逐样本方向平衡：每样本 cos 滑动窗口 + 跨样本难度基准。
        _hi_cos_hist = {}
        _hi_hard_hist = []
        _lag_lam = {k: 0.0 for k in args._lag_set}
        _lag_ema = {}
        _lag_last = {}
        _lag_prev_loss = None
        # 2026-12-02 A/B 可复现性：--reseed-before-loop 1 在循环起点重新播种。
        # 动机：seed 在 build_model **之前**就设了，模型初始化会消费 RNG，于是
        # 「同一 ckpt + 同一 seed、但架构不同」的两条臂在第一步就拿到不同的噪声 ε 和 σ
        # （实测 σ 首批 0.043 vs 0.208，loss 直接不可比）。在循环起点重置后，
        # 只要每步的 RNG 消费次数一致，两条臂的 ε/σ 序列就逐位相同。
        # 默认 0 = 不改历史行为；做受控 A/B 时必须显式开。
        if bool(int(getattr(args, "reseed_before_loop", 0) or 0)) and int(getattr(args, "seed", 0) or 0):
            import random as _random2
            _random2.seed(int(args.seed))
            torch.manual_seed(int(args.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(args.seed))
            print(f"[seed][loop] 循环起点重新播种 seed={args.seed}"
                  "（A/B 可复现模式：两条臂 ε/σ 序列应逐位一致）", flush=True)
        # 2026-12-07：gnorm 非有限（inf）的连续计数。inf 与"大但有限"本质同类
        # （都是梯度方向不可信），本该 skip 一小步；旧逻辑无条件 NAN-HALT，
        # 会把一次可恢复的瞬态尖峰升级成整轮停机（实测 A 组 step57 即因此中止，
        # 而同配方 r4 基线 1200 步内本身就有 18 次 GNORM-SKIP，属既存抖动）。
        # 连续 3 次才 halt，保留"真坏死"的保护。
        _gnf_streak = 0
        # 2026-12-07：loss 非有限（前向产出 NaN）同样按"跳过 micro"处理。
        # 旧逻辑一次 NaN 就整轮停机 —— 实测 A 组 step26 在 sigma=0.9023 因
        # x0hat 全 NaN 直接终止，而 step26 远早于第一个存档点(step100)，整轮白跑。
        # 单个 micro 的 NaN 不应污染其余 micro 的梯度；连续 3 次才认作真坏死。
        _lnf_streak = 0
        for step in _step_stream:
            _set_bsa_step(step)  # BSA 退火调度按 global_step 取值
            _bsa_st = _bsa_sched.state(step)
            # 2026-12-05 重要修正：`_bsa_st` 来自 AnnealedSparsitySchedule（旧调度器），
            # 它**只用于日志展示**，和真正执行的 bsa_policy 调度器是两套独立实现。
            # 日志里 bsakv 显示 0.10 而实际跑的是 0.60，曾因此误判「稀疏已生效」。
            # 这里改为读真实生效的 schedule 状态（attn_backend 里的进程级单例）。
            try:
                try:
                    from attn_backend import bsa_sparse_state as _bsa_real
                except ImportError:
                    from .attn_backend import bsa_sparse_state as _bsa_real
                _real = _bsa_real(step)
                if _real:
                    _bsa_st = _real
            except Exception:
                pass
            spec = sch[step - 1]
            # LR 调度按“真正执行的 optimizer.step”计数；跳步不推进 warmup/cosine。
            # 否则长程 skip 频繁时，名义步数>有效更新步数，lr 会衰减偏快。
            lr_spec = sch[min(max(n_applied, 0), len(sch) - 1)]
            # 边训边补：每 100 步重扫目录（新素材自动进池）
            if step % 100 == 0:
                pairs = [("ds1", args.ds1), ("ds3", args.ds3), ("ds4", args.ds4)]
                if args.p2_autogen:
                    pairs.append(("ds2", args.p2_out))
                for key, path in pairs:
                    if path and key in data:
                        # ds1 若启用了 extra/holdout/shuffle，池在启动时已定死，避免边训边重排
                        if key == "ds1" and (args.ds1_extra or args.holdout > 0 or args.shuffle_seed):
                            continue
                        fresh = list_pt(path)
                        if fresh:
                            data[key] = fresh
            # resume 冲击保护（2026-12-04）：权重是已经训了 N 步的，但优化器
            # 状态（Adafactor 的 row_var/col_var）从零开始，方差估计尚未收敛。
            # 此时直接上满 lr，长尾参数的更新步长会异常放大 —— 实测 gnorm 从
            # 6 一路飙到 22~31，随后前向溢出、loss 变 NaN（B 组 step1124、
            # D 组 step1143 均 NAN-HALT，A 组侥幸未炸）。这里在 resume 起点
            # 后的 LR_RESUME_WARMUP 步内把 lr 从 10% 线性升到 100%。
            # 从头训（start_step==1）不受影响。
            _lr_ramp = 1.0
            _wu = int(os.environ.get("LR_RESUME_WARMUP", "0") or 0)
            if _wu > 0 and start_step > 1:
                # 2026-12-08 全量审计修复：warmup 必须与 lr_spec 用同一个步数计数器。
                # 旧实现用名义步 (step-start_step)，而 lr_spec 用有效步 n_applied；
                # gnorm-skip 时 n_applied 不增但名义步继续 → ramp 提前结束 → lr 回满
                # → 优化器方差未稳继续爆 → 持续 skip 的死循环（2470→2570 实测 11/100 skip）。
                # 改用 n_applied - _applied_at_start，skip 步不推进 ramp。
                # 回滚：LR_RESUME_WARMUP_NAMED_STEPS=1 恢复旧名义步口径（A/B 对照）。
                _named = str(os.environ.get("LR_RESUME_WARMUP_NAMED_STEPS", "0")).strip() in (
                    "1", "true", "yes", "on")
                _k = max(0, (step - start_step) if _named else (n_applied - _applied_at_start))
                # 2026-12-09 续训进度保真修复（默认开、可回滚）：
                # 旧实现每次重启都从 0.1 重新爬满 _wu 步，等于把"已经训了多少"这件事
                # 忘掉。实测 2670(lrr=0.95) 重启后 2671 掉回 0.10，50 步只爬到 0.51
                # → 2720 相对 2570 全档 PSNR 掉 1.9~2.9 / SSIM 掉 0.032~0.047，
                # 这是纯调度假性退化，不是模型回退。
                # 修法：ramp 不再固定为"从 0.1 起爬"，而是与曲线进度挂钩 —— 若 resume
                # 起点已经越过本阶段的 warmup 窗口（_k_total >= _wu），说明旧进程早已
                # 走完爬坡，直接给满 1.0，只保留一次性的温和上限避免 Adafactor 方差
                # 未稳；未越过窗口时才从 0.1 爬。
                # 另加 lrr 断点续爬：lr_state 里存上次退出的 lrr，重启时以它为下界，
                # 确保 ramp 单调不倒退（防"越训 lr 越低"）。
                # 回滚：LR_RESUME_KEEP_PROGRESS=0 恢复旧的每次从 0.1 重爬行为。
                _keep = str(os.environ.get("LR_RESUME_KEEP_PROGRESS", "1")).strip().lower() not in (
                    "0", "false", "no", "off")
                if _keep:
                    _prev_applied = int(resume_train_state.get(
                        "applied_at_last_exit", n_applied))
                    _k_total = max(_k, _prev_applied - _applied_at_start
                                   if _prev_applied > _applied_at_start else 0)
                    # resume 起点是否已越过 warmup 窗口
                    if _k_total >= _wu:
                        _lr_ramp = 1.0
                    else:
                        _lr_ramp = min(1.0, 0.1 + 0.9 * (_k_total / float(_wu)))
                    # lrr 单调：不低于上次退出时记录的 lrr（若有）
                    _prev_lrr = float(resume_train_state.get("last_lr_ramp", 0.0) or 0.0)
                    _lr_ramp = max(_lr_ramp, min(1.0, _prev_lrr))
                    print(f"[resume-warmup] keep_progress=ON k={_k} k_total={_k_total} "
                          f"wu={_wu} prev_lrr={_prev_lrr:.3f} -> lrr={_lr_ramp:.3f} "
                          f"(回滚: LR_RESUME_KEEP_PROGRESS=0)", flush=True)
                else:
                    _lr_ramp = min(1.0, 0.1 + 0.9 * (_k / float(_wu)))
            # 2026-12-10 STIV P3：低 LR 受控微调系数（默认 1.0 不改变现有训练）
            _stiv_lr = float(getattr(args, "stiv_lr_scale", 1.0) or 1.0)
            for g in opt.param_groups:
                if not g.get("head_group"):
                    g["lr"] = lr_spec.lr * args.lr_scale * _GUARD["lr_scale"] * _lr_ramp * _stiv_lr
            if opt_gate is not None:
                # 门控 lr 跟随阶段 lr：始终以 2e-4 为基准按比例缩放。
                # 否则恒定 1e-4 跑满 16000 步会把 local gate 从 0.02 推到 >1。
                gate_scale = max(0.1, lr_spec.lr / 2e-4)
                # 2026-12-08 全量审计修复：独立 lr 参数组此前完全不乘 _lr_ramp，
                # warmup 期这些组仍以满 lr 更新，是 resume 冲击/梯度爆炸的推手之一。
                # 这里只乘 ramp（下限 0.1），不归零，保留"不能被 gate 调度清成 0"
                # 的设计意图。回滚：LR_RESUME_WARMUP_GROUPS=0 恢复旧行为。
                _group_ramp = (_lr_ramp if str(os.environ.get(
                    "LR_RESUME_WARMUP_GROUPS", "1")).strip().lower() not in (
                        "0", "false", "no", "off") else 1.0)
                for g in opt_gate.param_groups:
                    if g.get("head_final_group"):
                        # 输出投影走独立 AdamW，固定 head_final_lr；不能被
                        # gate=0 的调度清成 0，否则 final_proj 永远不更新。
                        g["lr"] = args.head_final_lr * _group_ramp
                    elif g.get("band_cond_group"):
                        g["lr"] = args.band_cond_lr * _group_ramp
                    elif g.get("band_head_group"):
                        g["lr"] = args.band_lr * _group_ramp
                    elif g.get("new_module_group"):
                        # 2026-11-28: 新模块组必须用独立 lr，不能落进 gate_lr。
                        g["lr"] = float(args.new_module_lr) * _group_ramp
                    elif g.get("freqrouter_group"):
                        # 2026-11-26 修复：freqrouter 设计 lr=1e-5（构造处
                        # make_optimizers freqrouter_group），此前落入 else 被
                        # gate_lr*gate_scale 覆盖到 ~1.7e-4（17×）。独立分支固定 1e-5。
                        g["lr"] = 1e-5 * _group_ramp
                    else:
                        # gate 组的 AdamW8bit 状态同样在 resume 时被重置，
                        # 一并走 lr 爬坡，避免门控前几十步被大更新推歪。
                        g["lr"] = args.gate_lr * gate_scale * _lr_ramp
            # P5 单独加大正则，结束后恢复
            want_wd = 1.5e-2 if spec.stage == "P5-anime" else args.weight_decay
            for g in opt.param_groups:
                if not g.get("head_group"):
                    g["weight_decay"] = want_wd

            # Stage-2 gate warmup: linear 0 -> target over the configured window.
            # Setting every step below target guarantees g=0 at the first step;
            # once the window ends the gate is left to the optimizer.
            if _new_gate_params:
                _w = int(args.new_gate_warmup)
                _p = min(1.0, max(0.0, (step - _new_gate_start) / float(max(1, _w))))
                if step <= _new_gate_start + _w:
                    _gv = float(args.new_gate_target) * _p
                    for _gn, _gp in _new_gate_params:
                        _gp.data.fill_(_gv)
                    if step == _new_gate_start + _w:
                        print(f"[new-gate] warmup complete at step {step}, g={_gv:.4f} "
                              f"params={len(_new_gate_params)}", flush=True)

            # REPA 阶段2 解冻：跨过 unfreeze_step 后把 repa_proj 交给 new_module 组
            # （该组启动时已包含这些参数，此处只翻 requires_grad，不重建优化器）。
            if _repa_active and not _repa_unfrozen and step >= int(args.repa_unfreeze_step):
                for _rp in _repa_proj.parameters():
                    _rp.requires_grad_(True)
                _repa_unfrozen = True
                print(f"[repa] stage-2 解冻 repa_proj @ step {step} "
                      f"（new_module 组, lr={float(args.new_module_lr):.3e}）", flush=True)

            opt.zero_grad(set_to_none=True)
            if opt_gate is not None:
                opt_gate.zero_grad(set_to_none=True)
            if probe_log is not None:
                probe_log.snapshot(model)
            prof_on = os.environ.get("SAKIKO_PROFILE") == "1"
            prof = {"data": 0.0, "fwd": 0.0, "aux": 0.0, "bwd": 0.0,
                    "clip": 0.0, "opt": 0.0}
            prof_step0 = time.time()
            # 2026-12-03 提速#4：辅助统计留 GPU 累加，只在日志步取回。
            # step_loss/step_zero/step_cos/step_cos_dc/step_hi_gnorm 仍是 Python float：
            # 它们参与 running/best_loss/min() 每步控制流，改张量会把同步挪到别处。
            _ZERO = torch.zeros((), device=device, dtype=torch.float32)
            def _stat_t(v):
                return (v.detach().float() if isinstance(v, torch.Tensor)
                        else torch.as_tensor(float(v), device=device, dtype=torch.float32))
            step_loss, step_zero, step_cos = 0.0, 0.0, 0.0
            step_cos_dc = 0.0
            step_patch = _ZERO.clone()

            step_anti = _ZERO.clone()

            step_detail = _ZERO.clone()

            step_skipreg = _ZERO.clone()

            step_boundary = _ZERO.clone()

            step_patchbnd = _ZERO.clone()

            step_chstd = _ZERO.clone()

            step_psd = _ZERO.clone()

            step_frame = _ZERO.clone()

            step_tokenbd = _ZERO.clone()

            step_corr = _ZERO.clone()

            step_corr_pen = _ZERO.clone()

            step_tbdf = _ZERO.clone()

            step_vmag = _ZERO.clone()

            step_corr_w = _ZERO.clone()

            step_rms_w = _ZERO.clone()

            step_scale_reg = _ZERO.clone()

            step_pre_l2 = _ZERO.clone()

            step_flat = _ZERO.clone()

            step_std = _ZERO.clone()

            step_local = _ZERO.clone()

            step_spec = _ZERO.clone()

            step_temporal = _ZERO.clone()

            # MDM-TL 分项诊断（方向/幅值/细节/运动占比）
            step_mdir = _ZERO.clone()
            step_mmag = _ZERO.clone()
            step_mdet = _ZERO.clone()
            step_mwdet = _ZERO.clone()
            step_mfrac = _ZERO.clone()
            step_lmotion = _ZERO.clone()
            step_lstatic = _ZERO.clone()

            step_fdiff = _ZERO.clone()

            step_lag_patch = _ZERO.clone()

            step_lag_hf = _ZERO.clone()

            step_lag_fdiff = _ZERO.clone()

            step_msc = _ZERO.clone()

            # 2026-12-07 联合损失分项（频域项复用 step_x0f；此处只记低噪 cosine）
            step_x0_lp = _ZERO.clone()

            _lag_metrics = {}
            step_x0 = _ZERO.clone()

            step_msnr = _ZERO.clone()
            # 2026-12-09 NSPH-V + f-loss + w(t) 统计
            step_vw = _ZERO.clone()
            step_nsph = _ZERO.clone()
            step_nsph_scale = _ZERO.clone()
            step_floss = _ZERO.clone()

            step_hi_lowfreq = _ZERO.clone()

            step_ms_anti = _ZERO.clone()

            step_antigrid = _ZERO.clone()

            step_x0cos = _ZERO.clone()

            step_coarse = _ZERO.clone()

            step_repa = _ZERO.clone()
            step_route = _ZERO.clone()

            step_syn = _ZERO.clone()

            step_gspx = _ZERO.clone()

            step_spb = _ZERO.clone()

            step_viab = _ZERO.clone()
            step_gstab = _ZERO.clone()
            step_rho = _ZERO.clone()
            step_vlo = _ZERO.clone()
            step_vhi = _ZERO.clone()
            step_vsproj_g = _ZERO.clone()
            step_vgate_g = _ZERO.clone()

            step_hi_mult = _ZERO.clone()

            step_dc = _ZERO.clone()

            step_stdreg = _ZERO.clone()

            step_x0hp = _ZERO.clone()

            step_structure = _ZERO.clone()
            step_sem_gate = _ZERO.clone()      # 2026-12-09 语义 gate 目标拉引
            step_second_order = _ZERO.clone()  # 2026-12-07 二阶差分 loss
            step_clsc = _ZERO.clone()          # 2026-12-07 CLSC-lite 跨层关系
            step_ebm_energy = _ZERO.clone()    # 2026-12-07 EBM 四能量对比 loss
            step_causal = _ZERO.clone()
            step_redundancy = _ZERO.clone()

            step_x0f = _ZERO.clone()

            step_x0f_low = _ZERO.clone()

            step_x0f_mid = _ZERO.clone()

            step_x0f_high = _ZERO.clone()

            step_x0fft = 0.0          # 阶段1独立 FFT 分支
            step_x0wpt = 0.0          # 阶段1独立 WPT 分支
            step_x0dtc = 0.0          # DTCWPT 双树复小波包分支
            step_x0fft_n = 0          # 触发次数（accum 内 micro 数）
            step_x0wpt_n = 0
            step_x0dtc_n = 0
            step_vbl = _ZERO.clone()

            step_vbm = _ZERO.clone()

            step_vbh = _ZERO.clone()

            step_bsreg = _ZERO.clone()

            step_ltv = _ZERO.clone()

            step_lc = _ZERO.clone()

            # 2026-12-03：σ 统计留 GPU 累加，避免每个 micro 都 float() 同步。
            # 只在日志步（--log-every，默认20）一次性取回，同步从每步3次降到每20步3次。
            step_t_sum = torch.zeros((), device=device, dtype=torch.float32)
            step_t_n = 0
            step_t_min = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            step_t_max = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
            step_boosted = 0
            step_hi_gnorm = 0.0
            skip_update = False
            _nmb = max(1, int(getattr(args, "micro_batch", 1) or 1))
            # 2026-12-07 辅助项降频：重项(x0f 多级 WPT / redundancy 通道 bmm)
            # 每 accum 个 micro 才算一次（即每个 optimizer step 一次）。
            # 因 backward 统一除 args.accum，降频项的 loss 与 metric 都乘回
            # _AUX_DECIMATE，保证有效梯度权重、日志口径与旧行为一致。
            # 回滚：--no-aux-decimate → _AUX_DECIMATE=1（每 micro 都算，原样）。
            _AUX_DECIMATE = (1 if bool(getattr(args, "no_aux_decimate", False))
                             else max(1, int(args.accum)))
            for micro in range(args.accum):
                prof_t0 = time.time()
                if prof_on:
                    torch.cuda.synchronize()
                sample_idx = sample_cursor
                sample_cursor += _nmb
                sigma = None
                _fpath = None
                _fpaths = []
                _frame_valid = None  # F1: 9f→13f 补齐帧mask；None=全帧有效
                _valid_T = None      # F1: 频域/统计量辅助只取真实帧数
                if spec.mode == "distill":
                    if _nmb > 1:
                        raise SystemExit(
                            "[micro-batch] distill 分支按教师缓存逐条取数，暂不支持 "
                            f"--micro-batch {_nmb}；请改回 1，或改用 --accum 提高有效 batch")
                    _pick = sampler.next_file() if sampler is not None else None
                    _fpath = _pick
                    _fpaths = [_pick]
                    x0, t_emb, text_emb, teacher_nt, target = make_batch(
                        args, device, dtype, None, sample_idx, data["ds2"], None,
                        teacher_file=_pick)
                    # 缓存里的 9f 仍是 T=3，和 13f 混蒸时同样补齐到 T=4
                    if x0.dim() == 5 and x0.shape[2] != args.T:
                        if x0.shape[2] > args.T:
                            raise RuntimeError(f"distill latent T={x0.shape[2]} > args.T={args.T}")
                        reps = args.T - x0.shape[2]
                        _valid_T = int(x0.shape[2])
                        if getattr(args, "frame_mask_padded", True):
                            _frame_valid = torch.ones(
                                x0.shape[0], 1, args.T, 1, 1,
                                device=device, dtype=torch.float32)
                            _frame_valid[:, :, args.T - reps:, :, :] = 0.0
                        x0 = torch.cat([x0, x0[:, :, -1:].repeat(1, 1, reps, 1, 1)], dim=2)
                        if teacher_nt is not None:
                            _nt, _tt = teacher_nt
                            if _nt.dim() == 5 and _nt.shape[2] != args.T:
                                if _nt.shape[2] > args.T:
                                    raise RuntimeError(f"teacher_nt T={_nt.shape[2]} > args.T={args.T}")
                                _nt = torch.cat([_nt, _nt[:, :, -1:].repeat(1, 1, reps, 1, 1)], dim=2)
                            teacher_nt = (_nt, _tt)
                        if target is not None and target.shape[2] != args.T:
                            if target.shape[2] > args.T:
                                raise RuntimeError(f"target T={target.shape[2]} > args.T={args.T}")
                            target = torch.cat([target, target[:, :, -1:].repeat(1, 1, reps, 1, 1)], dim=2)
                    if args.p2_resigma:
                        # P2 教师缓存 t 分布偏高 σ；但旧实现把 cache t 整个丢掉后
                        # 均匀/Shift 重采样，导致高 σ 段的 v_teacher 也一起丢掉。
                        # 现在：--t-high-ratio>0 时，高 σ 分支优先复用 cache t + v_teacher；
                        # 缓存 t 不够高才回退到高 σ 重采样 + 精确 noise-x0。
                        _nt, _cache_t = teacher_nt
                        _B = x0.shape[0]
                        _cache_t = _cache_t.reshape(-1).float()
                        if _cache_t.numel() == 1 and _B > 1:
                            _cache_t = _cache_t.expand(_B).contiguous()
                        _u = torch.rand(_B, device=device, dtype=torch.float32)
                        if args.t_sched == "teacher":
                            _s = float(args.t_shift)
                            _t = (_s * _u) / (1.0 + (_s - 1.0) * _u)
                        else:
                            _t = _u
                        _high_ratio = float(args.t_high_ratio)
                        if (_high_ratio <= 0.0
                                and float(args.t_sigma_min) >= float(args.p2_high_min_sigma)):
                            # A0 用 --p2-resigma --t-sigma-min 0.5 时，默认就应保留
                            # 缓存 t/v_teacher，不再被“重采样”无条件丢掉。
                            _high_ratio = 1.0
                        if _high_ratio > 0.0:
                            _hi = torch.rand(_B, device=device, dtype=torch.float32) < _high_ratio
                            _cache_ok = ((_cache_t >= float(args.p2_high_min_sigma))
                                         & (_cache_t >= float(args.t_sigma_min))
                                         & (_cache_t <= float(args.t_sigma_max)))
                            _hi_cache = _hi & _cache_ok
                            _hi_t = torch.where(_cache_ok, _cache_t,
                                                0.5 + 0.5 * _u)
                            _lo_t = 0.5 * _u
                            _t = torch.where(_hi, _hi_t, _lo_t)
                            _exact = (_nt.float() - x0.float()).to(dtype)
                            _mask = _hi_cache.reshape(_B, *([1] * (target.dim() - 1)))
                            target = torch.where(_mask, target, _exact)
                        else:
                            target = (_nt.float() - x0.float()).to(dtype)
                        _t.clamp_(min=float(args.t_sigma_min),
                                  max=float(args.t_sigma_max))
                        t_new = _t.to(dtype)
                        t_emb = sinusoidal_timestep_embedding(t_new, args.t_dim).to(dtype)
                        teacher_nt = (_nt, t_new)
                else:
                    # 2026-12-07 micro-batch：逐样本取素材再沿 batch 维拼接。
                    # _buf（预分配 out= 缓冲）在 N>1 时禁用——两次 make_batch 会写同一块
                    # 内存，导致第 0 个样本被第 1 个覆盖（静默串样本）。
                    _xs, _fps = [], []
                    for _j in range(_nmb):
                        _self_pick = (samplers[spec.ds].next_file()
                                      if spec.ds in samplers else None)
                        _fpj = _self_pick
                        if _fpj is None and spec.ds in data and data[spec.ds]:
                            try:
                                _seq = data[spec.ds]
                                _fpj = _seq[(sample_idx + _j) % len(_seq)]
                            except Exception:
                                _fpj = None
                        _xj, _, _, _ntj, _tj = make_batch(
                            args, device, dtype,
                            ([_self_pick] if _self_pick else data[spec.ds]),
                            sample_idx + _j, None,
                            (_buf if _nmb == 1 else None))
                        _xs.append(_xj)
                        _fps.append(_fpj)
                    x0 = _xs[0] if _nmb == 1 else torch.cat(_xs, dim=0)
                    teacher_nt, target = _ntj, _tj
                    _fpaths = _fps
                    _fpath = _fps[0]
                    # 2026-11-30 修复：真实 latent 自监督路径里 make_batch 返回的是
                    # CPU/FP32 张量（disk 缓存口径），而噪声/条件已在 GPU/BF16。
                    # 不在这里统一设备+dtype，torch.randn(out=) 会 dtype 不匹配，
                    # 且 target=noise-x0 会跨设备失败。教师路径已在 make_batch 内转好。
                    x0 = x0.to(device=device, dtype=dtype)
                    # 2026-11-23 性能修复：9f 的 T=3 与 13f 的 T=4 交替会让 Triton 每步重编译，
                    # 实测 16s/step。统一把 9f 末帧复制补齐到 T=4，形状固定后再训。
                    if x0.dim() == 5 and x0.shape[2] != args.T:
                        if x0.shape[2] > args.T:
                            raise RuntimeError(f"latent T={x0.shape[2]} > args.T={args.T}")
                        reps = args.T - x0.shape[2]
                        _valid_T = int(x0.shape[2])
                        if getattr(args, "frame_mask_padded", True):
                            _frame_valid = torch.ones(
                                x0.shape[0], 1, args.T, 1, 1,
                                device=device, dtype=torch.float32)
                            _frame_valid[:, :, args.T - reps:, :, :] = 0.0
                        x0 = torch.cat([x0, x0[:, :, -1:].repeat(1, 1, reps, 1, 1)], dim=2)
                    _nb = _buf.get("noise")
                    if _nb is None or _nb.shape != x0.shape or _nb.dtype != dtype:
                        _nb = torch.empty(x0.shape, device=device, dtype=dtype)
                        _buf["noise"] = _nb
                    torch.randn(x0.shape, device=device, dtype=dtype, out=_nb)
                    noise = _nb
                    _tb = _buf.get("t")
                    if _tb is None or _tb.shape != (x0.shape[0],) or _tb.dtype != torch.float32:
                        _tb = torch.empty(x0.shape[0], device=device, dtype=torch.float32)
                        _buf["t"] = _tb
                    _u = _buf.get("u")
                    if _u is None or _u.shape != (x0.shape[0],):
                        _u = torch.empty(x0.shape[0], device=device, dtype=torch.float32)
                        _buf["u"] = _u
                    torch.rand(x0.shape[0], device=device, dtype=torch.float32, out=_u)
                    if args.t_sched == "teacher":
                        s = float(args.t_shift)
                        # sigma = s·u/(1+(s-1)·u)，与 comfy time_snr_shift 完全一致
                        _tb.copy_((s * _u) / (1.0 + (s - 1.0) * _u))
                    else:
                        _tb.copy_(_u)
                    if args.sigma_course:
                        # 2026-11-29 自适应分阶段 σ 课程：
                        #   前 hi 比例步数只采高σ(>0.5) → 先学全局结构起点；
                        #   中段全σ → 补全；后 lo 比例步数偏低σ → 抠细节。
                        _frac = step / max(1.0, float(args.until_step))
                        _lo_g = float(args.sigma_course_hi)
                        _hi_g = 1.0 - float(args.sigma_course_lo)
                        if args.sigma_log_uniform:
                            # 课程段内走对数分布，但范围限定在当前段的 [lo,hi]，
                            # 不能用全局 log 覆盖（否则课程失效）。
                            if _frac < _lo_g:
                                _seg_lo, _seg_hi = 0.5, 1.0
                            elif _frac >= _hi_g:
                                _seg_lo, _seg_hi = float(args.sigma_log_min), 0.5
                            else:
                                _seg_lo, _seg_hi = float(args.sigma_log_min), 1.0
                            _lg = torch.log(torch.tensor(_seg_lo))
                            _lh = torch.log(torch.tensor(_seg_hi))
                            _tb.copy_(torch.exp(_lg + _u * (_lh - _lg)).float())
                        else:
                            if _frac < _lo_g:
                                _tb.copy_(0.5 + 0.5 * _u)
                            elif _frac >= _hi_g:
                                _tb.copy_(0.5 * _u)
                            else:
                                _tb.copy_(_u)
                    elif args.sigma_log_uniform:
                        # 2026-11-29 对数均匀采样：log 空间均匀 → 高σ占比天然更高，
                        # 与 Min-SNR 权重同向叠加，放大高σ有效梯度总量。
                        _lg = torch.log(torch.tensor(float(args.sigma_log_min)))
                        _lh = torch.log(torch.tensor(max(float(args.t_sigma_max), 0.99)))
                        _tb.copy_(torch.exp(_lg + _u * (_lh - _lg)).float())
                    elif args._sigma_bands:
                        # 按显式 σ 段配额采样：段间按权重、段内均匀。
                        # 例：高噪 0.8-1.0 占 40%，不再被 uniform 的 20% 上限卡住。
                        _u2 = torch.rand_like(_u)
                        _w = torch.tensor([w for _, _, w in args._sigma_bands],
                                          device=device, dtype=torch.float32)
                        _cum = torch.cumsum(_w, dim=0)
                        _bi = torch.searchsorted(_cum, _u, right=False)
                        _bi = _bi.clamp_max(len(args._sigma_bands) - 1)
                        _blo = torch.tensor([b[0] for b in args._sigma_bands],
                                            device=device, dtype=torch.float32)[_bi]
                        _bhi = torch.tensor([b[1] for b in args._sigma_bands],
                                            device=device, dtype=torch.float32)[_bi]
                        _tb.copy_(_blo + (_bhi - _blo) * _u2)
                    elif args.t_high_ratio > 0.0:
                        # 混合采样：高噪段 [0.5,1] 占比 p，其余低噪段 [0,0.5)。
                        # 用于验证“高 σ 结构先学”的课程，不改模型/显存。
                        _hi = torch.rand_like(_u) < float(args.t_high_ratio)
                        _tb.copy_(torch.where(_hi, 0.5 + 0.5 * _u, 0.5 * _u))
                    if args.t_sigma_min > 0.0 or args.t_sigma_max < 1.0:
                        _tb.clamp_(min=float(args.t_sigma_min),
                                   max=float(args.t_sigma_max))
                    t = _tb.to(dtype)
                    if (args.sigma_audit_every > 0
                            and step % int(args.sigma_audit_every) == 0):
                        _tf = _tb.float()
                        print(f"[sigma-audit] step={step} mean={float(_tf.mean()):.4f} "
                              f"hi80={float((_tf >= 0.8).float().mean()):.3f} "
                              f"lo30={float((_tf < 0.3).float().mean()):.3f}", flush=True)
                    target = noise - x0
                    teacher_nt = (noise, t)
                noise, t = teacher_nt
                text_tokens = None
                text_mask = None
                field_tokens = None
                field_mask = None
                semantic_tokens = None
                semantic_token_mask = None
                _text_valid = None
                # 2026-11-29 修复条件错配：self 阶段按本步实际样本 _fpath 读真文本
                # （与 text_tokens 同源、严格对齐）。此前 self 全程零文本，采样喂真文本，
                # 训练/采样分布错配。distill 分支的 text_emb 已由 make_batch 读取，不覆盖。
                if (spec.mode == "self" and getattr(args, "text_emb_dir", "")
                        and bool(getattr(args, "self_text", True)) and _fpath):
                    from train_backbone import _load_external_text_emb
                    # micro-batch：逐素材读各自的文本嵌入再拼批，禁止用第 0 个广播
                    # （那会让同批两个样本吃到同一句 prompt，条件与画面错配）。
                    _tes = [
                        _load_external_text_emb(
                            os.path.join(args.text_emb_dir, os.path.basename(_fp)),
                            device, dtype, args.cond_dim)
                        for _fp in (_fpaths or [_fpath])
                    ]
                    text_emb = (torch.cat(_tes, dim=0) if len(_tes) > 1 else _tes[0])
                    text_emb = text_emb.expand(x0.shape[0], -1).contiguous()
                # UMT5-XXL Enhanced：语义 token 与 pooled 文本逐素材同源读取。
                if (bool(getattr(args, "semantic_token", True))
                        and getattr(args, "text_emb_dir", "")
                        and bool(getattr(args, "self_text", True)) and _fpath):
                    from train_backbone import _load_external_semantic_tokens
                    _sts = [
                        _load_external_semantic_tokens(
                            os.path.join(args.text_emb_dir, os.path.basename(_fp)),
                            device, dtype,
                            int(getattr(args, "semantic_token_count", 64)),
                            int(getattr(args, "semantic_token_dim", 512)))
                        for _fp in (_fpaths or [_fpath])
                    ]
                    semantic_tokens = (torch.cat(_sts, dim=0) if len(_sts) > 1
                                       else _sts[0])
                    semantic_tokens = semantic_tokens.expand(
                        x0.shape[0], -1, -1).contiguous()
                    # 有效 token mask：Refiner key_padding_mask / 交叉注意力屏蔽 /
                    # pooled mask-aware mean 都靠它。缺字段时退化旧口径但必须告警。
                    from train_backbone import _load_external_semantic_token_mask
                    _tk_cnt = int(getattr(args, "semantic_token_count", 64))
                    _ms = [
                        _load_external_semantic_token_mask(
                            os.path.join(args.text_emb_dir, os.path.basename(_fp)),
                            _tk_cnt)
                        for _fp in (_fpaths or [_fpath])
                    ]
                    if all(m is not None for m in _ms):
                        semantic_token_mask = (
                            torch.stack(_ms, 0) if len(_ms) > 1
                            else _ms[0].unsqueeze(0))
                        semantic_token_mask = semantic_token_mask.to(device)
                        semantic_token_mask = semantic_token_mask.expand(
                            x0.shape[0], -1).contiguous()
                    else:
                        _warn_token_mask_missing(args.text_emb_dir)
                if getattr(args, "text_token_dir", "") and _fpath:
                    # 2026-12-08 L2：逐素材读取 token 序列并按 micro-batch 拼批。
                    # 旧代码在 micro_batch>1 时直接 SystemExit（"序列长度可能不同"）；
                    # 现在缓存按有效 token 存（长度随样本变化），这里按批内最大长度
                    # 右侧零填充，padding 位 mask=False → cross-attn 的 SDPA 屏蔽掉，
                    # 与逐条前向严格等价，不再牺牲 micro-batch 配方。
                    from train_backbone import load_text_tokens
                    _tts, _tms = [], []
                    for _fp in (_fpaths or [_fpath]):
                        _t1, _m1 = load_text_tokens(
                            args.text_token_dir, os.path.basename(_fp),
                            device, dtype,
                            token_dim=int(args.text_cross_text_dim))
                        _tts.append(_t1[0])
                        _tms.append(_m1[0])
                    if len(_tts) > 1:
                        _Lmax = max(int(t.shape[0]) for t in _tts)
                        _tts = [torch.nn.functional.pad(
                                    t, (0, 0, 0, _Lmax - int(t.shape[0])))
                                if int(t.shape[0]) < _Lmax else t for t in _tts]
                        _tms = [torch.nn.functional.pad(
                                    m, (0, _Lmax - int(m.shape[0])), value=False)
                                if int(m.shape[0]) < _Lmax else m for m in _tms]
                        text_tokens = torch.stack(_tts, dim=0)
                        text_mask = torch.stack(_tms, dim=0)
                    else:
                        text_tokens = _tts[0].unsqueeze(0)
                        text_mask = _tms[0].unsqueeze(0)
                # 2026-12-08 结构化字段槽：逐素材读取 ENTITY/APPEARANCE/SPATIAL/
                # ACTION/ORIGINAL_PROMPT 的独立槽向量，与 text_tokens 同源同 basename。
                if getattr(args, "text_field_dir", "") and _fpath:
                    from train_backbone import load_structured_fields
                    _fts, _fms = [], []
                    for _fp in (_fpaths or [_fpath]):
                        _f1, _m1 = load_structured_fields(
                            args.text_field_dir, os.path.basename(_fp),
                            device, dtype,
                            n_fields=int(getattr(args, "structured_field_count",
                                                 5) or 5),
                            field_dim=int(getattr(args, "structured_field_dim",
                                                  3072) or 3072))
                        _fts.append(_f1[0])
                        _fms.append(_m1[0])
                    field_tokens = torch.stack(_fts, dim=0)
                    field_mask = torch.stack(_fms, dim=0)
                # CFG 训练：20% 样本走 null 分支。null 必须是 zero token +
                # 全 True mask；全 False mask 会让 SDPA 产生 NaN。
                # 2026-12-04 修补：池化 text_emb 必须同步置零——此前只清
                # text_tokens，cond_proj/style/vlm 仍吃到真文本，无条件分支
                # 实际从未训练（CFG 在 ckpt 上外推未训练方向出方块的根因）。
                if float(getattr(args, "text_dropout", 0.0) or 0.0) > 0.0:
                    _p = float(args.text_dropout)
                    _drop = torch.rand(x0.shape[0], device=device) < _p
                    if bool(_drop.any()):
                        if text_tokens is not None:
                            text_tokens = text_tokens.clone()
                            text_mask = text_mask.clone()
                            text_tokens[_drop] = 0.0
                            text_mask[_drop] = True
                        if text_emb is not None:
                            text_emb = text_emb.clone()
                            text_emb[_drop] = 0.0
                        if semantic_tokens is not None:
                            semantic_tokens = semantic_tokens.clone()
                            semantic_tokens[_drop] = 0.0
                        if semantic_token_mask is not None:
                            semantic_token_mask = semantic_token_mask.clone()
                            # 全 False = 该样本无有效语义 token；injector 内部
                            # 用乘法掩码做零贡献，等价真正的 null 条件。
                            semantic_token_mask[_drop] = False
                        if field_tokens is not None:
                            # 结构化字段槽也必须同步走 null：否则无条件分支
                            # 仍然通过字段槽看到真文本，CFG 方向被污染。
                            field_tokens = field_tokens.clone()
                            field_tokens[_drop] = 0.0
                            if field_mask is not None:
                                field_mask = field_mask.clone()
                                field_mask[_drop] = False
                    _text_valid = (~_drop).to(dtype).view(-1, 1)
                # 2026-12-06 空文本默认路由（显式、可复现）：
                # text_dropout 命中时上方已置 zero token + 全 True mask + text_emb 归零；
                # 未命中但文本缓存缺失时，沿用同一口径构造 null 条件，绝不广播 -inf，
                # 也不让 text_cross 变死开关。_text_valid 标 0 表示本样本不贡献文本对齐 loss。
                if _text_valid is None:
                    _text_valid = torch.ones(x0.shape[0], 1, device=device, dtype=dtype)
                    if (text_tokens is None and text_emb is not None
                            and bool(getattr(args, "text_dropout", 0.0) or 0.0) > 0.0):
                        # 只有池化文本而无 token：按 null 路由把池化文本也归零，
                        # 与 text_dropout 命中分支完全同口径（避免两条 null 路径）。
                        text_emb = torch.zeros_like(text_emb)
                        _text_valid = torch.zeros_like(_text_valid)
                if data_reporter is not None and spec.ds == "ds1":
                    # micro-batch：逐样本登记，否则 2 个样本只留 1 条账，data-gate 统计会漏
                    _rep_paths = _fpaths or [_fpath]
                    for _j, _fpj in enumerate(_rep_paths):
                        try:
                            _tj = (t[_j:_j + 1] if t.numel() > 1 else t)
                            _xj = (x0[_j:_j + 1] if x0.shape[0] > 1 else x0)
                            data_reporter.record(step, micro, spec.ds, _fpj, _tj, _xj)
                        except Exception as _rep_e:
                            print(f"[data-gate-report][warn] step {step} micro {micro} "
                                  f"统计失败: {_rep_e}", flush=True)
                if args.cond_mode == "fixed":
                    # 修复（2026-11-23，两条分支共用）：
                    # 1) 真实 t -> 正弦时间步嵌入（内部乘 1000 对齐教师）；
                    # 2) 2026-11-29：self 与 distill 都保留 make_batch 读到的真文本。
                    #    此前只有 distill 保留，P1 自监督全程零文本，而采样喂真文本，
                    #    条件分布错配（训练零条件 / 采样真条件）是出片失败的关键根因之一。
                    #    只有没给文本缓存或显式 --no-self-text 才回退 zeros。
                    t_emb = sinusoidal_timestep_embedding(t, args.t_dim).to(dtype)
                    _text_dir_on = bool(getattr(args, "text_emb_dir", ""))
                    _keep_text = _text_dir_on and (
                        spec.mode == "distill" or bool(getattr(args, "self_text", True)))
                    if _keep_text:
                        # 2026-12-03：用布尔全零判定替代 float(abs().max())，
                        # 后者每步一次 GPU→CPU 标量同步；bool(tensor.all()) 同为该开销，
                        # 但可配合下方条件只在配置了 text-emb-dir 时执行（本轮未配，恒跳过）。
                        if text_emb is None or bool((text_emb == 0).all()):
                            # 条件丢弃把整批置零属合法无条件分支（CFG 训练需要），
                            # 不能按"缺文本嵌入"fatal；仅在非丢弃导致的全零时拒绝。
                            _all_dropped = (_text_valid is not None
                                            and bool((_text_valid == 0).all()))
                            if not _all_dropped:
                                raise RuntimeError(
                                    f"text_emb_dir 已设置但本步 text_emb 为零/为空 "
                                    f"(mode={spec.mode}, ds={spec.ds})")
                    else:
                        text_emb = torch.zeros(x0.shape[0], args.cond_dim,
                                               device=device, dtype=dtype)
                    sigma = t.float().view(-1, 1).to(dtype)
                tv = t.view(-1, 1, 1, 1, 1)
                xt = (1 - tv) * x0 + tv * noise
                # ===== 2026-12-10 STIV P1+P2：任务采样 + 首帧替换 =====
                # 三任务 t2v/ti2v/i2v 按 (seed,step,micro) 确定性分派，不消耗训练 RNG。
                # 首帧替换仅 I2V/TI2V：xt[:,0] <- x0[:,0]（干净 latent，复用现有 VAE）。
                _stiv_task = None
                _stiv_img_cond = False
                if _stiv_on and spec.mode == "self":
                    _stiv_task = _stiv_sampler.task(int(step), int(micro))
                    _stiv_counts[_stiv_task.value] += 1
                    # 图像 dropout 命中 → 退化为 T2V 语义（首帧也加噪、全帧 loss）
                    _stiv_img_cond = (
                        _stiv_task in (_StivTask.TI2V, _StivTask.I2V)
                        and not _stiv_sampler.image_drop(
                            int(step), int(micro),
                            float(getattr(args, "stiv_image_dropout", 0.05))))
                    xt = _stiv_replace_first(xt, x0, _stiv_img_cond)
                    # 首帧 loss mask：新张量，T2V 逐位等价旧 frame_valid
                    _frame_valid = _stiv_frame_mask(
                        _frame_valid, tuple(x0.shape), _stiv_img_cond, device=device)
                    # P2：I2V 的"无文本"是任务定义，不是 dropout。放在任务采样之后，
                    # 同步清零所有文本槽（text_mask 全 True 防 SDPA NaN）。
                    if _stiv_task == _StivTask.I2V and _stiv_img_cond:
                        (text_emb, text_tokens, text_mask, semantic_tokens,
                         semantic_token_mask, field_tokens, field_mask,
                         _text_valid) = _stiv_no_text(
                            text_emb, text_tokens, text_mask, semantic_tokens,
                            semantic_token_mask, field_tokens, field_mask,
                            _text_valid)
                # 2026-12-01 B 类接线：当前 ds1 batch 没有原生 VLM/style/ref 字段。
                # 用现有条件构造明确标注的代理输入，让模块真正进入前向：
                # - VLM hidden：文本 token（[B,L,4096]）优先，否则 text_emb 单 token；
                # - style tokens：同一文本条件经 cond_proj 投到主干 dim，detach 后使用；
                # - ref latent：当前噪声 latent 的第一帧（不用 x0，避免目标泄漏）。
                _vlm_hidden = None
                if getattr(model, "vlm_injector", None) is not None:
                    # 2026-12-08 L2 修复：vlm_hidden 走 Qwen3-VL 的 4096 维 bridge，
                    # 而新加载的 text_tokens 是 Wan text_embedder 的 3072 维序列，
                    # 只服务 text_cross。二者不可复用（旧代码 text_tokens 恒 None
                    # 才没暴露这个维度冲突）。保持原代理输入：pooled text_emb。
                    _vlm_hidden = text_emb.unsqueeze(1)
                _style_tokens = None
                if getattr(model, "style_encoder", None) is not None:
                    # cond_proj 接收 cond_dim pooled embedding；VLM token 序列由独立 bridge 消费。
                    with torch.no_grad():
                        _style_tokens = model.cond_proj(text_emb.unsqueeze(1)).detach()
                _scene_ast = None
                if (bool(getattr(args, "uscc_ast_from_prompt", False))
                        and getattr(args, "text_emb_dir", "") and _fpath):
                    from train_backbone import _load_external_prompt
                    _pr = _load_external_prompt(
                        os.path.join(args.text_emb_dir, os.path.basename(_fpath)))
                    if _pr is not None:
                        from sdsx.control.prompt_ast import scene_ast_from_prompt
                        _scene_ast = scene_ast_from_prompt(_pr)
                _ref_latent = None
                if getattr(model, "ref_align_encoder", None) is not None:
                    _ref_latent = xt[:, :, :1].contiguous()
                _crossmodal_budget = (0.5 if getattr(model, "crossmodal", None)
                                      is not None else None)
                _cond_extra = {
                    "vlm_hidden": _vlm_hidden,
                    "style_tokens": _style_tokens,
                    "ref_latent": _ref_latent,
                    "crossmodal_budget": _crossmodal_budget,
                    "scene_ast": _scene_ast,
                }
                # 2026-12-02 双先验：整微批分派，strict null 清掉所有隐藏语义路径，
                # partial 只保留池化文本（方案 B），full 保持原条件不变。
                _prior_task_label = None
                if _task_sampler is not None:
                    from dual_prior_tasks import PriorCondition, PriorTask, select_condition
                    _task_now = _task_sampler.task(int(step), int(micro))
                    _prior_task_label = _task_now.value
                    _sid = os.path.basename(str(_fpath or "")) if _fpath else ""
                    _rec = _partial_sidecar.get(_sid) if (_partial_sidecar is not None and _sid) else None
                    _partial_cond = None
                    if _task_now is PriorTask.PARTIAL:
                        if _rec is None or not _rec.pooled_text_path:
                            raise ValueError(
                                f"partial 任务样本 {_sid!r} 缺少侧车 pooled_text_path")
                        from train_backbone import _load_external_text_emb
                        _partial_text = _load_external_text_emb(
                            _rec.pooled_text_path, device, dtype, args.cond_dim)
                        _partial_cond = PriorCondition(text_emb=_partial_text)
                    _cond_now = select_condition(
                        _task_now,
                        PriorCondition(text_emb=text_emb, text_tokens=text_tokens,
                                       text_mask=text_mask, text_valid=_text_valid,
                                       compiled_scene=None),
                        _partial_cond)
                    text_emb = _cond_now.text_emb
                    text_tokens = _cond_now.text_tokens
                    text_mask = _cond_now.text_mask
                    _text_valid = _cond_now.text_valid
                    if _task_now is not PriorTask.FULL:
                        # strict null / partial：不得从 vlm/style/ref/budget/scene 泄漏语义。
                        _cond_extra["vlm_hidden"] = None
                        _cond_extra["style_tokens"] = None
                        _cond_extra["ref_latent"] = None
                        _cond_extra["crossmodal_budget"] = 0.0
                        _cond_extra["scene_ast"] = None
                        _cond_extra.pop("msp_targets", None)
                        _cond_extra.pop("gspx_targets", None)
                    # 让 NASR 用真实训练步号（此前无人写入，warmup 恒为 0）。
                    model._train_step = int(step)
                # 2026-12-02 MSP：语义槽的掩码建模目标来自**干净 latent**。
                # 只在模型确实带 msm_encoder 时构造；no_grad + detach，
                # 目标编码器不向主干回传，也不参与主 loss 的生成图。
                if (getattr(model, "msm_encoder", None) is not None
                        and _prior_task_label in (None, "full")):
                    with torch.no_grad():
                        _cond_extra["msp_targets"] = model.msm_encoder(x0).detach()
                if (getattr(model, "gspx", None) is not None
                        and _prior_task_label in (None, "full")):
                    with torch.no_grad():
                        _cond_extra["gspx_targets"] = model.gspx.state_encoder(x0).detach()
                elif step == 0 and micro == 0:
                    print("[msp] model.msm_encoder 缺失，本步不产语义规划监督",
                          flush=True)
                if step == 0 and micro == 0:
                    print(f"[enable-all] cond sources: "
                          f"vlm={'text_tokens' if text_tokens is not None else 'text_emb'} "
                          f"style={'on' if _style_tokens is not None else 'off'} "
                          f"ref={'first_xt' if _ref_latent is not None else 'off'} "
                          f"cross_budget={_crossmodal_budget}", flush=True)
                _rollout_x0_pred0 = None
                if args.rollout2:
                    # 轻量 2 步 rollout：σ=1 只做无梯度前向生成中间 x0，
                    # 再以正确的 flow 插值 (1-t)*x0_pred + t*noise 到 σ≈0.8，
                    # 最后一步才反传。显存只多一次无梯度前向，不加反传图。
                    if sigma is None:
                        raise RuntimeError("--rollout2 需要 cond-mode=fixed 且 sigma 非空")
                    _rB = x0.shape[0]
                    _r_t1 = torch.ones(_rB, device=device, dtype=torch.float32)
                    t = _r_t1.to(dtype)
                    t_emb = sinusoidal_timestep_embedding(t, args.t_dim).to(dtype)
                    sigma = t.float().view(-1, 1).to(dtype)
                    tv = t.view(-1, 1, 1, 1, 1)
                    xt = noise  # σ=1：纯噪声起步
                    _was_training = model.training
                    model.eval()
                    with torch.no_grad():
                        pred0 = model(xt, t_emb, text_emb, return_aux=False,
                                      sigma=sigma, backbone_no_grad=True,
                                      text_tokens=text_tokens, text_mask=text_mask,
                             field_tokens=field_tokens, field_mask=field_mask,
                                      semantic_tokens=semantic_tokens,
                                      semantic_token_mask=semantic_token_mask,
                                      text_valid=_text_valid, **_cond_extra)
                        x0_pred0 = (xt.float() - tv.float() * pred0.float()).detach()
                    del pred0
                    model.train(_was_training)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    _r_t = torch.full((_rB,), float(args.rollout2_mid_sigma),
                                      device=device, dtype=torch.float32)
                    t = _r_t.to(dtype)
                    t_emb = sinusoidal_timestep_embedding(t, args.t_dim).to(dtype)
                    sigma = t.float().view(-1, 1).to(dtype)
                    tv = t.view(-1, 1, 1, 1, 1)
                    noise = torch.randn_like(x0)
                    xt = ((1.0 - tv.float()) * x0_pred0.float()
                          + tv.float() * noise.float()).to(dtype)
                    target = (noise.float() - x0.float()).to(dtype)
                    _rollout_x0_pred0 = x0_pred0
                    if os.environ.get("SAKIKO_MEM_TRACE") == "1":
                        print(f"[memtrace] step={step} micro={micro} rollout2 "
                              f"mid={float(_r_t.mean().detach()):.4f} "
                              f"x0_pred_std={float(x0_pred0.std().detach()):.4f}", flush=True)
                elif args.self_renoise:
                    # exposure-bias fix：第一步只做无梯度前向拿当前模型的 x0 预测，
                    # 再把 x0_pred 用新噪声加回 --sr-sigma 区间训练第二步。
                    # 训练输入不再是纯教师缓存轨迹，而是模型自己的错误分布。
                    if sigma is None:
                        raise RuntimeError("--self-renoise 需要 cond-mode=fixed 且 sigma 非空")
                    _was_training = model.training
                    model.eval()  # 预前向关掉 full_head 的 training 辅助分支，降峰值
                    with torch.no_grad():
                        pred0 = model(xt, t_emb, text_emb, return_aux=False,
                                      sigma=sigma, backbone_no_grad=True,
                                      text_tokens=text_tokens, text_mask=text_mask,
                             field_tokens=field_tokens, field_mask=field_mask,
                                      semantic_tokens=semantic_tokens,
                                      semantic_token_mask=semantic_token_mask,
                                      text_valid=_text_valid, **_cond_extra)
                        x0_pred0 = (xt.float() - tv.float() * pred0.float()).detach()
                    del pred0
                    model.train(_was_training)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    _sr_B = x0.shape[0]
                    _sr_u = torch.rand(_sr_B, device=device, dtype=torch.float32)
                    _sr_t = _sr_u.mul_(float(args.sr_sigma_max - args.sr_sigma_min))
                    _sr_t.add_(float(args.sr_sigma_min))
                    t = _sr_t.to(dtype)
                    t_emb = sinusoidal_timestep_embedding(t, args.t_dim).to(dtype)
                    sigma = t.float().view(-1, 1).to(dtype)
                    tv = t.view(-1, 1, 1, 1, 1)
                    noise = torch.randn_like(x0)
                    # 2026-11-26 修复：原实现是 x0_pred + t*noise，漏了 (1-t)，
                    # 在 σ=0.5 时实际把 x0 幅值放大到 1.5 倍；正确插值是
                    # (1-t)*x0_pred + t*noise。
                    xt = ((1.0 - tv.float()) * x0_pred0.float()
                          + tv.float() * noise.float()).to(dtype)
                    target = (noise.float() - x0.float()).to(dtype)
                    if os.environ.get("SAKIKO_MEM_TRACE") == "1":
                        print(f"[memtrace] step={step} micro={micro} self_renoise "
                              f"sigma_mean={float(_sr_t.mean().detach()):.4f} "
                              f"x0_pred_std={float(x0_pred0.std().detach()):.4f}", flush=True)
                if prof_on:
                    torch.cuda.synchronize()
                    prof["data"] += time.time() - prof_t0
                    prof_t0 = time.time()
                # 记录本 micro 实际生效的 σ（rollout/self-renoise 重采样后的最终 t），
                # 供日志统计 mean/min/max 证明高/低 σ 区间真的落到训练步上。
                _t_flat = t.detach().float().reshape(-1)
                # 异步化：张量留在 GPU 上累加，不再每个 micro 都 float() 拉回 CPU。
                step_t_sum = step_t_sum + _t_flat.mean()
                step_t_min = torch.minimum(step_t_min, _t_flat.min())
                step_t_max = torch.maximum(step_t_max, _t_flat.max())
                step_t_n += 1
                # 双流 Head 的幅值目标：按当前 batch 真实 target v=noise-x0 的
                # per-sample RMS 动态给，废除固定 0.06+0.22*sigmoid 曲线。
                _fh = getattr(model, "full_head", None)
                if _fh is not None:
                    _trms = target.float().pow(2).mean(dim=(1, 2, 3, 4)).sqrt()
                    _fh._rms_target_ext = _trms.detach().repeat_interleave(x0.shape[2])
                _ms_feats = ([] if args.multi_scale_align_weight > 0 else None)
                # AHT-SDS-X：按开关派生各单元独立时钟；默认关 → _aht_clocks=None，
                # 主前向与基线逐 bit 等价。aux/二次前向（pred0/consistency/renoise）
                # 仍用各自独立 σ，不挂 AHT 时钟。
                _aht_clocks = None
                if getattr(args, "aht", False) and sigma is not None:
                    try:
                        from aht_clock import coupled_offset_clocks
                    except ImportError:
                        from .aht_clock import coupled_offset_clocks
                    _aht_clocks = coupled_offset_clocks(
                        sigma, delta=float(args.aht_delta),
                        four=(args.aht_clocks == "four"))
                pred = model(xt, t_emb, text_emb, return_aux=False, sigma=sigma,
                             backbone_no_grad=bool(args.freeze_backbone or args.train_mod_only),
                             text_tokens=text_tokens, text_mask=text_mask,
                             field_tokens=field_tokens, field_mask=field_mask,
                                      semantic_tokens=semantic_tokens,
                                      semantic_token_mask=semantic_token_mask,
                             text_valid=_text_valid,
                             feature_pool=_ms_feats, clocks=_aht_clocks,
                             **_cond_extra)
                # 2026-12-09 前向 NaN 自动清洗（默认开，回滚 PYRAGATE_FWD_SANITIZE=0）：
                # 主前向输出若含 NaN/±Inf，只擦掉坏元素并记录日志，避免整个 micro
                # 变 NaN 触发 NAN-HALT 浪费整段训练。posinf/neginf 显式 0.0。
                pred = _sanitize_forward_output(pred, step, micro, tag="pred-main")
                _main_enc_feature = getattr(model, "_last_enc_feature", None)
                # 2026-12-09 SXPL 语义条件快照：shadow 在主循环尾部（远离这个
                # microbatch 作用域）才被调用，拿不到 semantic_tokens。这里把
                # 本步最后一次主前向用到的语义条件 detach 存下来，供 DPLShadow
                # 的 cond 通路使用（不进主干 loss，不影响梯度）。
                # 回滚：PYRAGATE_DPL_COND=0 时 shadow 完全忽略它。
                try:
                    _main_cond_snapshot = (
                        semantic_tokens.detach()
                        if semantic_tokens is not None else None)
                except (NameError, AttributeError):
                    _main_cond_snapshot = None
                # 2026-12-07 CLSC-lite：浅层 tap 必须在主前向立即快照，
                # 否则后续无梯度二次前向会覆盖它。教师侧 detach，学生侧为 enc 末端。
                # 优先用模型专用浅层 tap（layer=repa_layer//2）；老模型没有时
                # 才回退 REPA tap，并打显式告警（禁止静默用同层特征算出自欺欺人的 0）。
                _main_repa_tap = getattr(model, "_last_clsc_feature", None)
                if _main_repa_tap is None:
                    _main_repa_tap = getattr(model, "_last_repa_feature", None)
                    if (_main_repa_tap is not None and step == 1 and micro == 0
                            and float(getattr(args, "clsc_weight", 0.02)) > 0):
                        print("[aux][warn] clsc 专用浅层 tap 未产出，回退 REPA tap；"
                              "若其与 enc 末端同层则 CLSC 恒 0", flush=True)
                # 关键：主前向的 aux 属性必须立刻快照。后面 flow-consist /
                # self-renoise 等无梯度二次前向会进 eval 并把 model 上的
                # _last_full_head_aux / _last_token_bd / _last_vmag_loss 覆盖成
                # None，导致日志 faux/tbd/vmag 恒 0、对应 loss 根本没加。
                _main_aux = {
                    "faux": getattr(model, "_last_full_head_aux", None),
                    "tbd": getattr(model, "_last_token_bd", None),
                    "corr": getattr(model, "_last_corr_defect", None),
                    "vmag": getattr(model, "_last_vmag_loss", None),
                    # 2026-12-07 接线修复：四项能量对比 loss 此前写入后无人读取。
                    "ebm_energy": getattr(model, "_last_ebm_aux", None),
                    "rms": getattr(model, "_last_out_rms", None),
                    "rtgt": getattr(model, "_last_rms_target", None),
                    "syntax": getattr(model, "_last_syntax_aux", None),
                    "msp": getattr(model, "_last_msp_aux", None),
                    "gspx": getattr(model, "_last_gspx_aux", None),
                    "spb": getattr(model, "_last_spb_aux", None),
                }
                # 2026-12-07 EBM 四能量 loss 权重（默认开、显式关回滚）
                _ebm_energy_w = (0.0 if getattr(args, "no_helios_ebm_energy", False)
                                 else float(getattr(args, "helios_ebm_energy_weight", 0.02)))
                # 历史日志里 faux/tbd/vmag 曾整段为 0：不是“损失没启用”，而是
                # 主前向后又被无梯度二次前向覆盖。现在快照已拿走；若仍然 None，
                # 至少打一次明确 warn，避免再次静默跳过。
                for _aux_key, _aux_w in (("faux", args.frame_aux),
                                         ("tbd", args.token_bd_loss),
                                         ("vmag", args.vmag_loss),
                                         ("syntax", args.syntax_aux_weight),
                                         ("spb", getattr(args, "spb_aux_weight", 0.0)),
                                         ("ebm_energy", _ebm_energy_w)):
                    if _aux_w > 0 and _main_aux[_aux_key] is None:
                        _tag = f"missing_{_aux_key}"
                        if _tag not in _AUX_WARNED:
                            _AUX_WARNED.add(_tag)
                            print(f"[aux][warn] {_aux_key} 权重={_aux_w:g} 但主前向未产出；"
                                  f"该项本步不会进 loss（检查模块/帧数/开关）", flush=True)
                if os.environ.get("SAKIKO_MEM_TRACE") == "1":
                    print(f"[memtrace] step={step} micro={micro} after_fwd "
                          f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.3f}GB "
                          f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GB", flush=True)
                if prof_on:
                    torch.cuda.synchronize()
                    prof["fwd"] += time.time() - prof_t0
                    prof_t0 = time.time()
                _pred_raw = pred.float()
                if args.predict_x0:
                    # x0 参数化：网络输出就是干净 latent。v 用 (xt-x0)/σ 反推，
                    # 高 σ 下不再允许“输出噪声”冒充速度场。
                    x0hat = _pred_raw
                    _sig_safe = tv.float().clamp_min(1e-3)
                    v_pred = (xt.float() - x0hat) / _sig_safe
                else:
                    x0hat = xt.float() - tv.float() * _pred_raw
                    v_pred = _pred_raw
                # 2026-12-09 第二道清洗：v_pred/x0hat 是真正进 MSE/cos 的量。
                # pred 擦成 0 后，predict_x0 下 v_pred=(xt-0)/σ 可能变成大值，
                # 所以在派生量上再擦一次，确保进 loss 前全有限。
                v_pred = _sanitize_forward_output(v_pred, step, micro, tag="v_pred")
                x0hat = _sanitize_forward_output(x0hat, step, micro, tag="x0hat")
                if (args.msc_weight > 0
                        and micro == args.accum - 1
                        and step >= int(args.msc_warmup)
                        and step % max(1, int(args.msc_every)) == 0
                        and _main_enc_feature is not None
                        and float(tv.float().mean()) >= float(args.msc_min_sigma)):
                    # 多 σ 表征一致性：主分支（当前 σ）与固定低 σ 锚点的 encoder
                    # 特征应保持同一结构方向。第二前向 no-grad，只回传主分支。
                    _sb = float(args.msc_sigma)
                    _tb2 = torch.full((x0.shape[0],), _sb, device=device, dtype=torch.float32)
                    _te2 = sinusoidal_timestep_embedding(
                        _tb2, model.cfg.t_emb_dim).to(torch.bfloat16)
                    _sig2 = _tb2.view(-1, 1).to(torch.bfloat16)
                    _xt2 = ((1.0 - _sb) * x0 + _sb * noise).to(dtype)
                    _was_train = model.training
                    try:
                        model.eval()
                        with torch.no_grad():
                            model(_xt2, _te2, text_emb, return_aux=False, sigma=_sig2,
                                  text_tokens=text_tokens, text_mask=text_mask,
                             field_tokens=field_tokens, field_mask=field_mask,
                                      semantic_tokens=semantic_tokens,
                                      semantic_token_mask=semantic_token_mask,
                                  text_valid=_text_valid, **_cond_extra)
                            _f2 = getattr(model, "_last_enc_feature", None)
                    finally:
                        model.train(_was_train)
                    if _f2 is not None:
                        _fa = _main_enc_feature.float()
                        _fb = _f2.float().detach()
                        _fa_p = _fa.mean(dim=1) if _fa.dim() >= 3 else _fa
                        _fb_p = _fb.mean(dim=1) if _fb.dim() >= 3 else _fb
                        _msc = (1.0 - torch.nn.functional.cosine_similarity(
                            _fa_p, _fb_p, dim=1, eps=1e-6)).mean()
                        loss = loss + args.msc_weight * _msc
                        step_msc += _stat_t(_msc.detach())
                # ------------------------------------------------------------------
                # Lazy-guard: a flow model can lower MSE by predicting a smooth
                # constant / washed-out field.  This check is deliberately
                # independent of the loss: it measures the actual x0 prediction
                # variance and direction against the real clean latent, and
                # also checks the output RMS.  It runs at the last accumulation
                # micro-step so it sees the same x0hat that will be backwarded.
                # ------------------------------------------------------------------
                if (args.lazy_guard and micro == args.accum - 1
                        and (step - start_step) >= int(args.lazy_guard_warmup)):
                    with torch.no_grad():
                        _lg_std = x0hat.float().std(dim=(1, 2, 3, 4))
                        _lg_tstd = x0.float().std(dim=(1, 2, 3, 4)).clamp_min(1e-6)
                        _lg_ratio = float((_lg_std / _lg_tstd).mean())
                        _lg_cos = float(torch.nn.functional.cosine_similarity(
                            x0hat.float().flatten(1), x0.float().flatten(1), dim=1).mean())
                        _lg_rms = getattr(model, "_last_out_rms", None)
                        _lg_rms = None if _lg_rms is None else float(_lg_rms)
                        _lg_rms_s = "-" if _lg_rms is None else f"{_lg_rms:.4f}"
                        _lg_bad = []
                        if _lg_ratio < float(args.lazy_guard_min_std_ratio):
                            _lg_bad.append(f"std_ratio={_lg_ratio:.4f}<{args.lazy_guard_min_std_ratio:g}")
                        if _lg_cos < float(args.lazy_guard_min_cos):
                            _lg_bad.append(f"x0_cos={_lg_cos:.4f}<{args.lazy_guard_min_cos:g}")
                        if _lg_rms is not None and _lg_rms < float(args.lazy_guard_min_out_rms):
                            _lg_bad.append(f"out_rms={_lg_rms:.4f}<{args.lazy_guard_min_out_rms:g}")
                        if _lg_bad:
                            _msg = (f"[lazy-guard] step={step} micro={micro} "
                                    f"std_ratio={_lg_ratio:.4f} x0_cos={_lg_cos:.4f} "
                                    f"out_rms={_lg_rms_s} FAIL: {'; '.join(_lg_bad)}")
                            print(_msg, flush=True)
                            if args.lazy_guard_action == "raise":
                                raise RuntimeError(_msg)
                        elif step % max(1, int(args.lazy_guard_log_every)) == 0:
                            print(f"[lazy-guard] step={step} std_ratio={_lg_ratio:.4f} "
                                  f"x0_cos={_lg_cos:.4f} out_rms={_lg_rms_s} PASS",
                                  flush=True)
                # v3 hybrid loss：高 σ 偏 v，低 σ 偏 x0；单输出仍是 x0/或纯 v。
                # 这不是“双头参数化”，只是逐样本损失权重，数学上可落地。
                _sig_flat = (sigma.detach().float().reshape(-1)
                             if sigma is not None else torch.ones(
                                 x0.shape[0], device=x0.device))
                # 2026-12-10 X3D 训练端观测：只登记 σ 桶 + 身份校验，
                # 不读缓存值、不写 pred，因此不改 loss/梯度/显存。
                # 关闭：PYRAGATE_X3D_TRAIN=0。仅 micro==0 每步观测一次。
                if _x3d_train is not None and micro == 0:
                    try:
                        _x3d_train.observe(float(_sig_flat.mean()), step)
                    except Exception as _x3e:
                        print(f"[x3d-train][warn] observe 失败（不影响训练）: {_x3e}",
                              flush=True)
                _hi_mask = _sig_flat >= float(
                    args.x0_hi_balance_threshold
                    if args.x0_hi_cos_balance > 0
                    else args.x0_high_sigma_threshold)
                if args.hybrid_loss:
                    # 2026-11-27 修复：x0 参数化下 v_pred=(xt-x0hat)/σ，
                    # v_se 自带 1/σ²；v 权重必须用 σ² 抵消，否则 σ=0.001
                    # 时实际梯度放大 1000 倍，会把训练炸出 loss=53.8/gnorm=703。
                    # 非 x0 参数化时 v_pred 无 1/σ，仍按 σ 加权。
                    if args.predict_x0:
                        _hyb_v_w = _sig_flat.clamp(0.0, 1.0).pow(2)
                    else:
                        _hyb_v_w = _sig_flat.clamp(0.0, 1.0)
                    _hyb_x0_w = (1.0 - _sig_flat).clamp(0.0, 1.0)
                    if args.x0_high_sigma_weight > 0:
                        # 只抬高 σ≥threshold 的 x0 权重下限，不动低 σ。
                        _hi_mask = _sig_flat >= float(args.x0_high_sigma_threshold)
                        _hi_floor = torch.full_like(
                            _hyb_x0_w, float(args.x0_high_sigma_weight))
                        _hyb_x0_w = torch.where(
                            _hi_mask, torch.maximum(_hyb_x0_w, _hi_floor),
                            _hyb_x0_w)
                    if args.x0_hi_cos_balance > 0:
                        # 逐样本高σ方向平衡：每个样本维护 cos 滑动窗口，
                        # 难度 = 1 - mean(window cos)；只放大比全局难度更难的样本。
                        # 只在 σ≥x0_hi_balance_threshold（默认0.8）生效。
                        _hi_mask = _sig_flat >= float(args.x0_hi_balance_threshold)
                        if bool(_hi_mask.any()):
                            _cos_s = torch.nn.functional.cosine_similarity(
                                x0hat.flatten(1).float(),
                                x0.flatten(1).float(), dim=1).detach()
                            _hard = (1.0 - _cos_s).clamp_min(0.0)
                            _mult = torch.ones_like(_hyb_x0_w)
                            _valid_hi = 0
                            for _bi in range(int(_sig_flat.shape[0])):
                                if float(_sig_flat[_bi]) < float(args.x0_hi_balance_threshold):
                                    continue
                                _key = f"s{int(sample_idx)}_{_bi}"
                                _hist = _hi_cos_hist.get(_key)
                                if _hist is None:
                                    _hist = []
                                    _hi_cos_hist[_key] = _hist
                                _hist.append(float(_cos_s[_bi]))
                                if len(_hist) > int(args.x0_hi_balance_window):
                                    del _hist[0]
                                _hard_ema = 1.0 - (sum(_hist) / len(_hist))
                                _hi_hard_hist.append(float(_hard_ema))
                                if len(_hi_hard_hist) > 200:
                                    del _hi_hard_hist[0]
                                _valid_hi += 1
                            if _valid_hi > 0 and _hi_hard_hist:
                                _g_hard = max(sum(_hi_hard_hist) / len(_hi_hard_hist), 1e-6)
                                for _bi in range(int(_sig_flat.shape[0])):
                                    if float(_sig_flat[_bi]) < float(args.x0_hi_balance_threshold):
                                        continue
                                    _hist = _hi_cos_hist.get(f"s{int(sample_idx)}_{_bi}", [])
                                    if not _hist:
                                        continue
                                    _hard_ema = 1.0 - (sum(_hist) / len(_hist))
                                    _mult[_bi] = torch.tensor(
                                        (_hard_ema / _g_hard) ** float(
                                            args.x0_hi_cos_balance_power),
                                        device=_mult.device, dtype=_mult.dtype
                                    ).clamp(float(args.x0_hi_balance_min),
                                            float(args.x0_hi_balance_max))
                                _hyb_x0_w = torch.where(
                                    _hi_mask, _hyb_x0_w * _mult, _hyb_x0_w)
                                step_hi_mult += _stat_t(_mult[_hi_mask].mean().detach())
                    else:
                        _hi_mask = _sig_flat >= float(args.x0_high_sigma_threshold)
                else:
                    _hyb_v_w = torch.ones_like(_sig_flat)
                    _hyb_x0_w = torch.ones_like(_sig_flat)
                if float(args.min_snr_gamma) > 0:
                    # 统一 x0 主目标：Min-SNR 模式下不再用 (1-σ) 把高σ x0 梯度
                    # 压到 0（那正是高σ欠训的直接机制），改由 Min-SNR 全σ平滑加权。
                    _hyb_x0_w = torch.ones_like(_sig_flat)
                _v_se = _masked_mean_spatial(
                    (v_pred - target.float()).pow(2), _frame_valid)

                # ===== 2026-12-09 主 v-loss：NSPH-V（Noise-Scaled Pseudo-Huber） =====
                # 三层：① 按 σ 桶 EMA 的 target v* 二阶矩做尺度归一化（不追预测误差）
                #       ② Pseudo-Huber（小误差二次、大误差线性，抗异常梯度）
                #       ③ 有界 SNR 权重 w(t)（v 参数化口径 snr_v=(1/σ)^p）
                # 关键限制（用户亲订）：尺度只来自 target v*，绝不来自预测误差；
                # Pseudo-Huber 的 δ 定义在归一化后的 r 空间，不照搬未归一化阈值。
                # 回滚：--no-nsph-v-enable 回旧 MSE(+w)；--no-v-w-enable 关 SNR 权重。
                _vw = None
                if bool(getattr(args, "v_w_enable", True)):
                    _sig_v = _sig_flat.detach().clamp_min(1e-3)
                    _snr_v = (1.0 / _sig_v).pow(float(getattr(args, "v_w_snr_pow", 2.0)))
                    _g_v = float(getattr(args, "min_snr_gamma", 5.0))
                    _vw = (_g_v / (_snr_v + _g_v)).clamp(
                        float(getattr(args, "v_w_min", 0.25)),
                        float(getattr(args, "v_w_max", 1.0)))
                    step_vw += _stat_t(_vw.mean().detach())

                _nsph_on = bool(getattr(args, "nsph_v_enable", True))
                if _nsph_on:
                    with torch.no_grad():
                        _nbins = max(2, int(getattr(args, "nsph_scale_bins", 8)))
                        _decay = float(getattr(args, "nsph_scale_decay", 0.99))
                        _eps_s = float(getattr(args, "nsph_scale_eps", 1e-6))
                        if (_NSPH_SCALE_STATE["m2"] is None
                                or int(_NSPH_SCALE_STATE["m2"].numel()) != _nbins
                                or float(_NSPH_SCALE_STATE["decay"]) != _decay):
                            # 初始化：用全 batch 的 target 二阶矩铺满所有桶（冷启动无偏）
                            _m2_init = float(target.float().pow(2).mean()) if target.numel() else 1.0
                            _NSPH_SCALE_STATE["m2"] = torch.full(
                                (_nbins,), _m2_init, device=device, dtype=torch.float32)
                            _NSPH_SCALE_STATE["bins"] = _nbins
                            _NSPH_SCALE_STATE["decay"] = _decay
                            if step <= 2:
                                print(f"[nsph-v] scale EMA init m2={_m2_init:.4f} "
                                      f"bins={_nbins} decay={_decay} delta="
                                      f"{float(getattr(args,'nsph_delta',1.0))}", flush=True)
                        # resume 修复：ckpt 里 m2 存的是 CPU tensor，恢复后必须搬回
                        # 训练 device，否则 _m2[_bin_idx] 索引时 device 不匹配崩溃。
                        _m2 = _NSPH_SCALE_STATE["m2"].to(device)
                        _NSPH_SCALE_STATE["m2"] = _m2  # 同步回，后续步与存档都在 device 上
                        # target v* 的逐样本二阶矩 [B]（detach，尺度不回传梯度）
                        _vstar_m2 = target.detach().float().pow(2).reshape(
                            target.shape[0], -1).mean(dim=1)
                        _bin_idx = (_sig_flat.detach() * _nbins).long().clamp(0, _nbins - 1)
                        for _b in range(_nbins):
                            _sel = (_bin_idx == _b)
                            if bool(_sel.any()):
                                _m2[_b] = _decay * _m2[_b] + (1.0 - _decay) * float(
                                    _vstar_m2[_sel].mean())
                        step_nsph_scale += _stat_t(_m2[_bin_idx].mean().detach())

                    # s(t) = sqrt(EMA m2 + eps) [B] → 广播到 [B,1,1,1,1]
                    _s_t = _m2[_bin_idx].clamp_min(_eps_s).sqrt()          # [B]
                    _s_b = _s_t.reshape(-1, *([1] * (v_pred.dim() - 1)))
                    _r = (v_pred.float() - target.float()) / _s_b         # 归一化残差
                    _delta = float(getattr(args, "nsph_delta", 1.0))
                    # Pseudo-Huber：δ²(√(1+(r/δ)²)−1)；大 r 用渐近式防 √ 溢出
                    _rq = (_r / _delta).abs()
                    _rho = torch.where(
                        _rq <= 1e4,
                        _delta * _delta * (torch.sqrt(1.0 + _rq * _rq) - 1.0),
                        _delta * _r.abs() - _delta * _delta)               # 渐近线性
                    _nsph_se = _masked_mean_spatial(_rho, _frame_valid)    # [B]
                    step_nsph += _stat_t(_nsph_se.mean().detach())

                    if args.hybrid_loss:
                        _base_v = _hyb_v_w * _nsph_se
                    else:
                        _base_v = _nsph_se
                    if _vw is not None:
                        _base_v = _base_v * _vw
                    loss = args.v_loss_weight * _base_v.mean()
                else:
                    # 回滚：旧 MSE（+可选 w 加权），逐位等价历史行为
                    if args.hybrid_loss:
                        _base_v = _hyb_v_w * _v_se
                        if _vw is not None:
                            _base_v = _base_v * _vw
                        loss = args.v_loss_weight * _base_v.mean()
                    else:
                        if _vw is not None:
                            loss = args.v_loss_weight * (_vw * _v_se).mean()
                        else:
                            loss = args.v_loss_weight * _masked_mean_all(
                                (v_pred - target.float()).pow(2), _frame_valid)

                # ===== 2026-12-09 f-loss (Focal Log-Frequency, arXiv:2609.02748) =====
                # Prediction-Loss Alignment：在 x0-space 算频谱误差（x0hat 已由
                # v_pred 解析得到），与 x-pred 参数化对齐；时间权重 1/max(σ,clip)²
                # 对应原文 1/(1-t)²（σ 与 t 方向相反，见函数 docstring）。
                _flw = float(getattr(args, "f_loss_weight", 0.0))
                if _flw > 0 and _valid_T is None:
                    try:
                        from x0_fourier_band_loss import focal_logfreq_loss as _focal
                        _sig_f = sigma.detach().float().reshape(-1).clamp_min(
                            float(getattr(args, "f_loss_sigma_clip", 0.10)))
                        _tw_f = (1.0 / _sig_f.pow(2)).clamp(
                            max=float(getattr(args, "f_loss_max_weight", 4.0)))
                        _fl = _focal(x0hat, x0, time_weight=_tw_f)
                        if bool(torch.isfinite(_fl)):
                            loss = loss + _flw * _fl
                            step_floss += _stat_t(_fl.detach())
                    except Exception as _fe:
                        # f-loss 是辅助项，任何异常不打断主训练（默认开但容错）
                        if step % 500 == 0:
                            print(f"[f-loss][warn] step={step} 跳过: {_fe}", flush=True)
                # 2026-12-07 联合损失 ②：低噪区 x0-space 空间低通 cosine。
                # 先对 x0hat/x0 在 (H,W) 做 AvgPool 低通再 cosine，方向监督落在结构，
                # 避开 hf_raw_hp/patch_subpixel 高频头；只在 σ≤阈值的 batch 启用。
                _xlp_on = (bool(getattr(args, "x0_lowpass_cos", True))
                           and os.environ.get("PYRAGATE_X0_LP_COS", "1").strip().lower()
                           not in ("0", "false", "off"))
                if (_xlp_on and float(args.x0_lowpass_cos_weight) > 0
                        and float(_sig_flat.mean()) <= float(args.x0_lowpass_sigma_max)):
                    _k = max(1, int(args.x0_lowpass_kernel))
                    _xb, _xc, _xt, _xh, _xw = x0hat.shape
                    _x0hat_lp = torch.nn.functional.adaptive_avg_pool2d(
                        x0hat.reshape(_xb * _xt, _xc, _xh, _xw),
                        (max(1, _xh // _k), max(1, _xw // _k)))
                    _x0_lp = torch.nn.functional.adaptive_avg_pool2d(
                        x0.float().reshape(_xb * _xt, _xc, _xh, _xw),
                        (max(1, _xh // _k), max(1, _xw // _k)))
                    _xlp_cos = torch.nn.functional.cosine_similarity(
                        _x0hat_lp.flatten(1), _x0_lp.flatten(1), dim=1)
                    _xlp_loss = float(args.x0_lowpass_cos_weight) * (1.0 - _xlp_cos).mean()
                    loss = loss + _xlp_loss
                    step_x0_lp += _stat_t(_xlp_loss.detach())
                    if not globals().get("_X0_LP_COS_LOGGED"):
                        globals()["_X0_LP_COS_LOGGED"] = True
                        print(f"[x0-lp-cos] 低噪区启用 kernel={_k} "
                              f"sigma_max={float(args.x0_lowpass_sigma_max):.2f} "
                              f"w={float(args.x0_lowpass_cos_weight):.3f} "
                              f"rollback=--no-x0-lowpass-cos/PYRAGATE_X0_LP_COS=0",
                              flush=True)
                # 高σ流向一致性：同一 batch 的 x0hat(σ) 与低σ分支 x0hat(σ*ratio)
                # 方向一致。低σ分支用 no_grad，省显存；只有高σ分支回传。
                if (args.flow_consist_weight > 0
                        and step % max(1, args.flow_consist_every) == 0
                        and float(_sig_flat.mean()) >= args.flow_consist_sigma_threshold):
                    _s_low = (_sig_flat * float(args.flow_consist_ratio)).clamp(1e-3, 1.0)
                    _tv_low = _s_low.to(dtype).view(-1, 1, 1, 1, 1)
                    _xt_low = ((1.0 - _tv_low.float()) * x0.float()
                               + _tv_low.float() * noise.float()).to(dtype)
                    _t_low = _s_low.to(dtype)
                    _t_emb_low = sinusoidal_timestep_embedding(
                        _t_low, args.t_dim).to(dtype)
                    _was_training = model.training
                    model.eval()
                    with torch.no_grad():
                        _pred_low = model(
                            _xt_low, _t_emb_low, text_emb, return_aux=False,
                            sigma=_s_low.view(-1, 1).to(dtype),
                            backbone_no_grad=True,
                            text_tokens=text_tokens, text_mask=text_mask,
                             field_tokens=field_tokens, field_mask=field_mask,
                                      semantic_tokens=semantic_tokens,
                                      semantic_token_mask=semantic_token_mask,
                            text_valid=_text_valid, **_cond_extra)
                        if args.predict_x0:
                            _x0_low = _pred_low.float()
                        else:
                            _x0_low = (_xt_low.float()
                                       - _tv_low.float() * _pred_low.float())
                    model.train(_was_training)
                    _fc = torch.nn.functional.cosine_similarity(
                        x0hat.flatten(1), _x0_low.detach().flatten(1), dim=1)
                    loss = loss + args.flow_consist_weight * (1.0 - _fc).mean()
                # 多尺度文本特征对齐：encoder/bottleneck/decoder 池化特征与
                # 文本 token 均值方向对齐。text_cls detach，只训视频侧特征。
                if (args.multi_scale_align_weight > 0 and _ms_feats
                        and len(_ms_feats) >= 3 and text_tokens is not None):
                    if text_mask is None:
                        _tcls = text_tokens.float().mean(dim=1)
                    else:
                        _m = text_mask.to(device=text_tokens.device,
                                          dtype=torch.float32)
                        if _m.ndim == 1:
                            _m = _m.unsqueeze(0)
                        _w = _m.unsqueeze(-1)
                        _tcls = ((text_tokens.float() * _w).sum(dim=1)
                                 / _w.sum(dim=1).clamp_min(1.0))
                    _tcls = _tcls.detach()
                    _aws = (float(args.align_w_shallow),
                            float(args.align_w_middle),
                            float(args.align_w_deep))
                    _align = loss.new_zeros(())
                    _wv = _text_valid.squeeze(1).float()
                    for _fi, _aw in zip(_ms_feats[:3], _aws):
                        if _aw <= 0:
                            continue
                        _fv = _fi.float()
                        _cos = torch.nn.functional.cosine_similarity(
                            _fv, _tcls, dim=1)
                        # CFG null 样本的 text token 全零，不能把特征往零向量对。
                        _align = _align + _aw * (
                            ((1.0 - _cos) * _wv).sum()
                            / _wv.sum().clamp_min(1.0))
                    loss = loss + args.multi_scale_align_weight * _align
                if args.repa_weight > 0:
                    if args.isara_mode == "isara":
                        try:
                            _loss_i, _stats_i = _compute_isara_loss(
                                model, args, step, x0, text_emb, _fpath, device,
                                sigma=sigma if sigma is not None else None)
                            loss = loss + _loss_i
                            step_repa += _stat_t(_stats_i["trd"])
                            step_route += _stat_t(_stats_i["route"])
                        except FileNotFoundError:
                            if _fpath not in _REPA_WARNED:
                                _REPA_WARNED.add(_fpath)
                                print(f"[isara][skip] 教师缓存未就绪 @ "
                                      f"{os.path.basename(str(_fpath))}，本批跳过 iSARA",
                                      flush=True)
                    else:
                        # REPA：消费模型独立 tap 槽 _last_repa_feature（不进 feature_pool），
                        # 经 repa_proj 投影到冻结 DINOv2 教师空间算 1-cos。学生侧留在反挂图内，
                        # 教师缓存侧 detach；只挂主 loss，不进 _x0_loss_hi 双回传路径。
                        _repa_tap = getattr(model, "_last_repa_feature", None)
                        _repa_proj = getattr(model, "repa_proj", None)
                        if _repa_tap is None or _repa_proj is None:
                            # fail-fast：REPA 已启用但 tap/投影缺失是接线 bug，不静默跳过。
                            raise RuntimeError(
                                f"[repa][fatal] _last_repa_feature/repa_proj 为 None "
                                f"（repa_dim={getattr(model.cfg, 'repa_dim', 0)}），REPA 接线缺失")
                        else:
                            try:
                                _repa_path = _repa_target_path(args.repa_cache_dir, _fpath)
                                if not _repa_path or not os.path.isfile(_repa_path):
                                    raise FileNotFoundError(
                                        _repa_path or "<empty repa_cache_dir>")
                                _repa_missing = False
                                _repa_tgt = _load_repa_target(
                                    _repa_path, device, _repa_proj.out_features)
                                _stu = _repa_proj(_repa_tap)  # [B,N,D]，学生侧不 detach
                                _Br, _Nr, _Dr = _stu.shape
                                _tg = _repa_tgt
                                if _tg.shape[0] == 1 and _Br > 1:
                                    _tg = _tg.expand(_Br, -1, -1)
                                if _tg.shape[0] != _Br:
                                    _tg = _tg[0:1].expand(_Br, -1, -1)
                                _Pt = int(_tg.shape[1])
                                if _Nr == _Pt:
                                    _s_feat = _stu.float()
                                    _t_feat = _tg.float()
                                else:
                                    pt, ph, pw = model.cfg.patch_size
                                    _T0, _H0, _W0 = x0.shape[2], x0.shape[3], x0.shape[4]
                                    _Hg, _Wg = _H0 // int(ph), _W0 // int(pw)
                                    if _Nr == _T0 * _Hg * _Wg:
                                        _g = _stu.view(_Br, _T0, _Hg, _Wg, _Dr).permute(
                                            0, 1, 4, 2, 3)
                                        _g = _g.reshape(_Br * _T0, _Dr, _Hg, _Wg)
                                        _gs = int(round(_Pt ** 0.5))
                                        _g = torch.nn.functional.interpolate(
                                            _g, size=(_gs, _gs), mode="bilinear",
                                            align_corners=False)
                                        _s_feat = (_g.reshape(_Br, _T0, _Dr, _gs, _gs)
                                                   .permute(0, 1, 3, 4, 2)
                                                   .reshape(_Br, _T0 * _gs * _gs, _Dr).float())
                                        if _tg.shape[1] != _s_feat.shape[1]:
                                            _tg2 = torch.nn.functional.interpolate(
                                                _tg.permute(0, 2, 1),
                                                size=_s_feat.shape[1], mode="linear",
                                                align_corners=False)
                                            _tg = _tg2.permute(0, 2, 1)
                                        _t_feat = _tg.float()
                                    else:
                                        _s_feat = _stu.float().mean(dim=1)
                                        _t_feat = _tg.float().mean(dim=1)
                                _t_feat = _t_feat.detach()
                                _cos = torch.nn.functional.cosine_similarity(
                                    _s_feat, _t_feat, dim=-1, eps=1e-6).clamp(-1, 1)
                                _repa_loss = (1.0 - _cos).mean()
                                _warm = max(0, int(args.repa_warmup))
                                _dec = max(1, int(args.repa_decay))
                                if step < _warm:
                                    _repa_scale = (float(step) / _warm) if _warm > 0 else 1.0
                                elif step < _warm + _dec:
                                    _repa_scale = 0.5 * (1.0 + math.cos(
                                        math.pi * (step - _warm) / _dec))
                                else:
                                    _repa_scale = 0.0
                                loss = (loss + float(args.repa_weight)
                                        * _repa_scale * _repa_loss)
                                step_repa += _stat_t(_repa_loss.detach())
                            except FileNotFoundError as _repa_miss:
                                # 缓存尚未补到该样本：本批跳过 REPA 项（不致命），
                                # 缓存补齐后自动恢复；每个文件只告警一次。
                                if _fpath not in _REPA_WARNED:
                                    _REPA_WARNED.add(_fpath)
                                    print(f"[repa][skip] 教师缓存未就绪 @ "
                                          f"{os.path.basename(str(_fpath))}，本批跳过 REPA",
                                          flush=True)
                            except Exception as _repa_e:
                                # 维度不符/对齐失败等接线问题仍 fail-fast，不静默跳过。
                                raise RuntimeError(
                                    f"[repa][fatal] 目标特征加载/对齐失败 @ {_fpath}: "
                                    f"{type(_repa_e).__name__}: {_repa_e}") from _repa_e
                if args.low_tv_loss > 0:
                    # 低频结构约束：对 low band 的 IFFT 结果算相邻像素 L1。
                    # 目标不是单纯压平，而是用 1e-4~1e-3 的小权重抑制
                    # “把低频摊成纯色块/剧烈跳变”两种偷懒解。
                    _low_tv = split_frequency_bands(x0hat)[0]
                    # _low_tv 是 5D [B,C,T,H,W]：H 差分切倒数第二维，W 差分切最后一维。
                    _tv_h = (_low_tv[..., 1:, :] - _low_tv[..., :-1, :]).abs().mean()
                    _tv_w = (_low_tv[..., :, 1:] - _low_tv[..., :, :-1]).abs().mean()
                    _tv = 0.5 * (_tv_h + _tv_w)
                    loss = loss + args.low_tv_loss * _tv
                    step_ltv += _stat_t(_tv.detach())
                if (args.rollout2_low_consistency > 0
                        and _rollout_x0_pred0 is not None):
                    # 两步 rollout 的低频结构一致性：第二部 x0hat 的 low band
                    # 必须贴住第一步自己生成的 low band，防止大轮廓在去噪中跳变。
                    _lc_a = split_frequency_bands(x0hat)[0]
                    _lc_b = split_frequency_bands(_rollout_x0_pred0)[0].detach()
                    _lc_rms = _lc_b.float().pow(2).mean(
                        dim=(1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)
                    _lc = torch.nn.functional.mse_loss(
                        _lc_a.float() / _lc_rms, _lc_b.float() / _lc_rms)
                    loss = loss + args.rollout2_low_consistency * _lc
                    step_lc += _stat_t(_lc.detach())
                _sig_w = 1.0
                if args.x0_sigma_weight or args.x0_sigma_power != 1.0:
                    # 2026-11-27 修复：必须逐样本按 σ 加权，不能取 batch mean。
                    # 旧实现用 mean(σ)^p，σ=0.98 的样本实际只拿到 batch 平均权重，
                    # 高σ x0 梯度被低σ样本稀释，这是高σ方向学不出来的直接原因。
                    # 现在 _sig_w 形状 [B]，高σ样本拿自己的 σ^p，低σ不被抬高。
                    _sig_w = _sig_flat.clamp(0.1, 1.0).pow(
                        float(args.x0_sigma_power))
                if float(args.min_snr_gamma) > 0:
                    # 2026-11-29 Min-SNR 加权（效果栈核心）：
                    #   snr = ((1-σ)/σ)²，w = clamp(gamma/snr, max=1)
                    #   低σ snr 大 → w<1 被压；高σ snr 小 → w=1 不压。
                    # 相对放大高σ有效梯度，全σ平滑无跳变（优于手动阈值）。
                    _snr = ((1.0 - _sig_flat.clamp(0.01, 0.99))
                            / _sig_flat.clamp(0.01, 0.99)).pow(2)
                    _g = float(args.min_snr_gamma)
                    if bool(getattr(args, "min_snr_soft", True)):
                        # 2026-12-07 平滑版：w=γ/(snr+γ)。snr→∞ 时 ≈γ/snr（同硬版），
                        # snr→0 时 →1（同硬版），中间连续可导，抹平 snr=γ 处 kink。
                        _msnr_w = _g / (_snr + _g)
                    else:
                        _msnr_w = (_g / _snr.clamp_min(1e-6)).clamp(max=1.0)
                    _sig_w = _sig_w * _msnr_w
                    step_msnr += _stat_t(_msnr_w.mean().detach())
                _x0_w = _sig_w * _hyb_x0_w
                _x0_ref = x0.float()
                if (args.x0_target == "teacher" and teacher_nt is not None
                        and target is not None):
                    # 真蒸馏：教师在该 t 的去噪估计 noise - v_teacher。
                    # 它是带布局的软目标（实测 cos≈0.59 vs 真实 x0），
                    # 比精确 noise-x0 更能把“画面结构”传给学生。
                    _x0_ref = (teacher_nt[0].float() - target.float()).clamp(-3.0, 3.0)
                # F1: 频域/全局统计量辅助只取真实帧，避免 9f 复制尾帧进入
                # DTCWPT / x0-dc / x0-std / coarse 等监督。
                _x0hat_freq = x0hat if _valid_T is None else x0hat[:, :, :_valid_T]
                _x0_ref_freq = _x0_ref if _valid_T is None else _x0_ref[:, :, :_valid_T]
                _x0_loss_hi = None
                if args.x0_loss > 0:
                    _x0_se = _masked_mean_spatial(
                        (x0hat - _x0_ref).pow(2), _frame_valid)
                    if float(args.loss_clip_sigma) > 0 and _x0_se.numel() > 1:
                        # 2026-11-29 loss 截断：单样本离群 se 截到 mean+k·std，
                        # 防高σ权重放大后个别样本梯度爆炸。detach 统计不带梯度。
                        _lm = _x0_se.detach().mean()
                        _ls = _x0_se.detach().std()
                        _cap = _lm + float(args.loss_clip_sigma) * _ls
                        _x0_se = _x0_se.clamp(max=float(_cap.detach()))
                    x0_mse = _x0_se.mean()
                    _x0_loss_all = args.x0_loss * (_x0_w * _x0_se).mean()
                    loss = loss + _x0_loss_all
                    if bool(_hi_mask.any()):
                        _x0_loss_hi = args.x0_loss * (
                            (_x0_w * _x0_se)[_hi_mask]).mean()
                    step_x0 += _stat_t(x0_mse.detach())
                if args.x0_coarse_weight > 0:
                    # NCR 粗粒度布局：高σ 先把 2×2 均值池化后的全局布局对齐，
                    # 不新增 coarse 参数头；必须复用 _x0_ref，不能改回 real x0。
                    _coarse_mask = _sig_flat >= float(args.x0_coarse_sigma)
                    if bool(_coarse_mask.any()):
                        _coarse_head = getattr(model, "coarse_x0_head", None)
                        if _coarse_head is not None:
                            _xp = _coarse_head(_x0hat_freq.float())
                            _rp = _coarse_head(_x0_ref_freq.float())
                        else:
                            _xp = torch.nn.functional.avg_pool3d(
                                _x0hat_freq.float(), kernel_size=(1, 2, 2),
                                stride=(1, 2, 2))
                            _rp = torch.nn.functional.avg_pool3d(
                                _x0_ref_freq.float(), kernel_size=(1, 2, 2),
                                stride=(1, 2, 2))
                        _coarse_se = (_xp - _rp).pow(2).mean(
                            dim=(1, 2, 3, 4))
                        _coarse_loss = args.x0_coarse_weight * (
                            (_x0_w * _coarse_se)[_coarse_mask]).mean()
                        loss = loss + _coarse_loss
                        step_coarse += _stat_t(_coarse_loss.detach())
                if args.x0_dc_loss > 0:
                    # DC 对齐（不是压零）：x0hat 的每通道(T,H,W)均值必须等于真实 x0 的
                    # 同口径均值。真实 latent 本身允许有正常偏色（每通道均值可达 ±0.4），
                    # 压零会把颜色洗掉；这里只罚“偏离真实 DC”的部分。
                    _dc = _x0hat_freq.mean(dim=(2, 3, 4))
                    _dc_t = _x0_ref_freq.mean(dim=(2, 3, 4)).detach()
                    dc_reg = torch.nn.functional.mse_loss(_dc, _dc_t)
                    loss = loss + args.x0_dc_loss * dc_reg
                    step_dc += _stat_t(dc_reg.detach())
                if args.x0_std_loss > 0:
                    # 幅值正则：每样本每通道 std 对齐真实 x0 的 std（真实侧 detach）。
                    _sd = _x0hat_freq.std(dim=(2, 3, 4), unbiased=False)
                    _sd_t = _x0_ref_freq.std(dim=(2, 3, 4), unbiased=False).detach()
                    std_reg = torch.nn.functional.mse_loss(_sd, _sd_t)
                    loss = loss + args.x0_std_loss * std_reg
                    step_stdreg += _stat_t(std_reg.detach())
                if args.x0_cos_high_weight > 0:
                    # 高 σ 方向监督：MSE 可被幅值/DC 项主导，cos 直接罚方向。
                    _cos_x0 = _masked_cos_x0(x0hat, _x0_ref, _frame_valid)
                    _cos_mask = _sig_flat >= float(args.x0_cos_high_threshold)
                    if bool(_cos_mask.any()):
                        cos_high = (1.0 - _cos_x0[_cos_mask]).mean()
                        loss = loss + args.x0_cos_high_weight * cos_high
                        step_x0cos += _stat_t(cos_high.detach())
                if args.x0_hp_loss > 0 or "hf" in args._lag_set:
                    # 只盯 2x2 patch 内高频，专门防 x0hat 退化成 32px 色块。
                    _B0, _C0, _T0, _H0, _W0 = x0hat.shape
                    _ph = x0hat.reshape(_B0, _C0, _T0, _H0 // 2, 2, _W0 // 2, 2)
                    _xh = _ph - _ph.mean(dim=(4, 6), keepdim=True)
                    _x0r = _x0_ref.reshape(_B0, _C0, _T0, _H0 // 2, 2, _W0 // 2, 2)
                    _x0h = _x0r - _x0r.mean(dim=(4, 6), keepdim=True)
                    # 2026-12-05 修复：min-snr 下 _sig_w 是逐样本 [B]，必须先把
                    # hp 残差归约成 [B] 再加权；旧实现拿标量 hp_mse 乘 [B] 权重，
                    # loss 被抬成向量，日志步 f-string 直接 TypeError。
                    _hp_se = (_xh - _x0h.detach()).pow(2)
                    if _frame_valid is not None:
                        _w7 = _frame_valid.to(
                            device=_hp_se.device, dtype=_hp_se.dtype).reshape(
                            _B0, 1, _T0, 1, 1, 1, 1)
                        _hp_se = ((_hp_se * _w7).sum(dim=tuple(range(1, _hp_se.ndim)))
                                  / _w7.sum(dim=tuple(range(1, _w7.ndim)))
                                  .clamp_min(1.0))
                    else:
                        _hp_se = _hp_se.mean(dim=tuple(range(1, _hp_se.ndim)))
                    # 2026-12-10 数值爆炸修复：_hp_se 是逐样本 [B] 的高频残差 MSE，
                    # 零初始化早期 x0hat 高频残差幅值可达 ~133 → MSE ~1.8e4 →
                    # gnorm~1e4 触发 gnorm-skip 白跑（实测 step1/4/6 x0hp=17830/23957/22456）。
                    # ★ 不能用 mean+k·std：micro-batch=1 时 [B] 只有 1 个元素，
                    #   std=0 ⇒ cap=自身 ⇒ clamp 无效（实测修复后仍 22163）。
                    # 改用「相对目标高频能量的 cap」，与 batch size 无关：
                    #   cap = clip_k × 目标高频能量(_x0h²) + floor
                    # 目标能量正常 ~0.1~1，cap~k~10；爆炸残差 133² 被截到 k 量级。
                    # 只对超过 cap 的离群步生效，正常步梯度数学不变。默认开；
                    # 回滚 PYRAGATE_X0HP_CLIP=0（恢复无截断旧路径）。
                    _hp_clip_k = float(os.environ.get("PYRAGATE_X0HP_CLIP", "10.0"))
                    if _hp_clip_k > 0:
                        # 目标高频能量 [B]：_x0h 形状 [B,C,T,h,2,w,2]，对非 B 维求均值
                        _tgt_hp_e = _x0h.detach().pow(2).mean(
                            dim=tuple(range(1, _x0h.ndim)))
                        _hp_cap = _hp_clip_k * _tgt_hp_e + 1.0
                        _hp_se = _hp_se.clamp(max=_hp_cap)
                    hp_mse = _hp_se.mean()
                    loss = loss + args.x0_hp_loss * (_sig_w * _hp_se).mean()
                    step_x0hp += _stat_t(hp_mse.detach())
                    if "hf" in args._lag_set:

                        _hf_ratio = _xh.std(dim=(4, 6)).mean() / (
                            _x0h.std(dim=(4, 6)).mean() + 1e-6)
                        _hf_coef = lagrange_coef(
                            _lag_lam.get("hf", 0.0), _hf_ratio,
                            args.lagrange_hf_target, args.lagrange_kp,
                            args.lagrange_lambda_max)
                        _hf_viol = torch.relu(
                            float(args.lagrange_hf_target) - _hf_ratio)
                        loss = loss + _hf_coef * _hf_viol
                        step_lag_hf += _stat_t(_hf_viol.detach())
                        _lag_metrics["hf"] = float(_hf_ratio.detach())

                # 2026-12-06 三项辅助损失（默认开，--no-*-loss 可关）：
                # 2026-12-07 类别标记（逐步落实，重项已降频）：
                #   [loss]   structure / causal / x0_hp / repa / gspx / spb
                #   [loss]   redundancy / x0f（重项，每 accum micro 一次）
                #   [metric] step_* 全部走 _stat_t=detach，不进 backward；
                #            x0f 的 band_ratios 在 no_grad 内
                #   [debug]  [NAN-DIAG] 系列（仅非有限时打印）
                #   [gradient_check] vg_sp / vg_gate（恒 0，待加诊断开关）
                # target 全部来自真实 x0 派生量，真值侧在函数内 detach。
                # 用已按 _valid_T 裁剪的 _x0hat_freq / _x0_ref_freq，
                # 掩码同步裁到同一帧数，避免 9f 复制尾帧进入监督。
                # 2026-12-10 STIV 修复：sdsx loss 族 frame_valid 口径是 [B,T]，
                # 训练侧 _frame_valid 是 [B,1,T,1,1]（padding mask / 首帧 mask）。
                # 历史路径 _frame_valid=None 时无碍；STIV 首帧 mask 后非 None，
                # 直接传 5D 会让 causal_loss 的 frame_valid[:,1:] 切 dim1(=1) 得空张量 ->
                # reshape [B,1,T-1,1,1] 崩。统一 squeeze 成 [B,T] 再裁帧。
                _sdsx_aux_fv = _frame_valid
                if _sdsx_aux_fv is not None:
                    if _sdsx_aux_fv.dim() == 5:
                        _sdsx_aux_fv = _sdsx_aux_fv[:, 0, :, 0, 0]   # [B,T]
                    elif _sdsx_aux_fv.dim() == 4:
                        _sdsx_aux_fv = _sdsx_aux_fv[:, 0, :, 0]      # [B,T]
                if _sdsx_aux_fv is not None and _valid_T is not None:
                    _sdsx_aux_fv = _sdsx_aux_fv[:, :_valid_T]
                if (bool(getattr(args, "structure_loss", True))
                        and float(getattr(args, "structure_weight", 0.05)) > 0):
                    # 2026-12-07：默认走 Cauchy 鲁棒版（异常残差梯度饱和）。
                    # --structure-cauchy-c 0 回滚到原 MSE 口径。
                    _l_struct = structure_gradient_cauchy_loss(
                        _x0hat_freq.float(), _x0_ref_freq.float(),
                        frame_valid=_sdsx_aux_fv,
                        cauchy_c=float(getattr(args, "structure_cauchy_c", 0.1)))
                    loss = loss + float(args.structure_weight) * _l_struct
                    step_structure += _stat_t(_l_struct.detach())
                # 2026-12-09 语义 gate 目标拉引（默认开、可回滚）：
                # 实测 step2475→2720 gate 从 0.0748 单调掉到 0.0654（-12.5%），
                # 同期 out_proj.absmean 1.000x 几乎没动 —— 语义注入只占主干 0.53%，
                # 真梯度信号被 3072 维稀释，gate 作为单标量被噪声主导往下漂。
                # 这里加弱正则把 gate 往 community 推荐量级（0.25）慢拉。
                # 权重默认 1e-3（对总 loss 影响约 1e-4 量级，不干扰主目标）。
                # 回滚：PYRAGATE_SEM_GATE_PROTECT=0（gate_regularizer 返回 0）/
                #       --semantic-token-gate-pull 0。
                _sem_gate_reg = None
                try:
                    _sem_inj = getattr(model, "semantic_token_injector", None)
                    if _sem_inj is not None and hasattr(_sem_inj, "gate_regularizer"):
                        _sem_gate_reg = _sem_inj.gate_regularizer()
                        if _sem_gate_reg is not None and float(_sem_gate_reg) != 0.0:
                            loss = loss + _sem_gate_reg.to(dtype=loss.dtype)
                            step_sem_gate = _stat_t(_sem_gate_reg.detach())
                except Exception:
                    _sem_gate_reg = None
                # 2026-12-07 二阶差分（拉普拉斯）：补一阶梯度没有的"变化趋势"约束。
                # 权重 0 回滚；与 structure loss 共用裁剪后的 x0hat/x0 与帧掩码。
                if float(getattr(args, "second_order_weight", 0.02)) > 0:
                    _l_second = second_order_diff_loss(
                        _x0hat_freq.float(), _x0_ref_freq.float(),
                        frame_valid=_sdsx_aux_fv)
                    loss = loss + float(args.second_order_weight) * _l_second
                    step_second_order += _stat_t(_l_second.detach())
                # 2026-12-07 CLSC-lite：跨层关系一致性（浅层 tap 教师 / enc 末端学生）。
                # 只在两者形状可比对时计算；关系矩阵按位置数降采样到 <=256 控制开销。
                # 2026-12-07 用户亲订"不准静默回退"：CLSC 无法计算时必须显式告警，
                # 不允许像 spb 那样静默产 0（审计记录：encoder 末端经 merges 下采样后
                # grid 与 repa_layer tap 不同，形状不等 → 本项恒 0）。
                if float(getattr(args, "clsc_weight", 0.02)) > 0:
                    _clsc_why = None
                    if _main_repa_tap is None:
                        _clsc_why = "repa tap 未产出（repa_proj/layer 不匹配）"
                    elif _main_enc_feature is None:
                        _clsc_why = "enc 末端特征未产出"
                    elif (_main_repa_tap.dim() != 3
                          or _main_enc_feature.dim() != 3
                          or _main_repa_tap.shape[0] != _main_enc_feature.shape[0]
                          or _main_repa_tap.shape[-1] != _main_enc_feature.shape[-1]):
                        _clsc_why = (f"两 tap 不可对齐 tap={tuple(_main_repa_tap.shape)} "
                                     f"enc={tuple(_main_enc_feature.shape)}"
                                     "（需同为 [B,N,D] 且 D/batch 一致）")
                    if _clsc_why is not None and step == 1 and micro == 0:
                        print(f"[aux][warn] clsc 权重={args.clsc_weight} 但无法计算："
                              f"{_clsc_why}；该项本步不进 loss", flush=True)
                if (float(getattr(args, "clsc_weight", 0.02)) > 0
                        and _main_repa_tap is not None
                        and _main_enc_feature is not None
                        and _main_repa_tap.dim() == 3
                        and _main_enc_feature.dim() == 3
                        and _main_repa_tap.shape[0] == _main_enc_feature.shape[0]
                        and _main_repa_tap.shape[-1] == _main_enc_feature.shape[-1]):
                    # 位置数可能不同（encoder 末端经 merges 下采样）。用自适应池化
                    # 统一到同一位置数，保证该项真的计算，而非形状不等就静默跳过。
                    _N_CAP = 256
                    _n_common = min(int(_main_enc_feature.shape[1]),
                                    int(_main_repa_tap.shape[1]), _N_CAP)
                    _fs = torch.nn.functional.adaptive_avg_pool1d(
                        _main_enc_feature.float().transpose(1, 2),
                        _n_common).transpose(1, 2)
                    _ft = torch.nn.functional.adaptive_avg_pool1d(
                        _main_repa_tap.float().transpose(1, 2).detach(),
                        _n_common).transpose(1, 2)
                    _fs_n = torch.nn.functional.normalize(_fs, dim=-1, eps=1e-6)
                    _ft_n = torch.nn.functional.normalize(_ft, dim=-1, eps=1e-6)
                    _as = _fs_n @ _fs_n.transpose(-1, -2)
                    _at = _ft_n @ _ft_n.transpose(-1, -2)
                    _l_clsc = (_as - _at).abs().mean()
                    if step == 1 and micro == 0:
                        print(f"[clsc][dbg] enc={tuple(_main_enc_feature.shape)} "
                              f"tap={tuple(_main_repa_tap.shape)} n={_n_common} "
                              f"same_ptr={_main_enc_feature.data_ptr()==_main_repa_tap.data_ptr()} "
                              f"Amean={_as.abs().mean().item():.5f} "
                              f"Tmean={_at.abs().mean().item():.5f} "
                              f"featdiff={(_fs-_ft).abs().mean().item():.5f} "
                              f"raw={_l_clsc.item():.8f}", flush=True)
                    loss = loss + float(args.clsc_weight) * _l_clsc
                    step_clsc += _stat_t(_l_clsc.detach())
                if (bool(getattr(args, "causal_loss", True))
                        and float(getattr(args, "causal_weight", 0.05)) > 0):
                    _l_causal = causal_loss(
                        _x0hat_freq.float(), None, _x0_ref_freq.float(),
                        frame_valid=_sdsx_aux_fv)
                    if _l_causal is not None:
                        loss = loss + float(args.causal_weight) * _l_causal
                        step_causal += _stat_t(_l_causal.detach())
                # [kind=loss] redundancy：通道去相关代理，重项(bmm B×C×C×N)。
                # 每 _AUX_DECIMATE 个 micro 算一次；乘回 decimate 保梯度/日志口径。
                if (bool(getattr(args, "redundancy_loss", True))
                        and float(getattr(args, "redundancy_weight", 0.02)) > 0
                        and (micro % _AUX_DECIMATE == 0)):
                    _l_red = redundancy_loss(_x0hat_freq.float())
                    if _l_red is not None:
                        loss = loss + (_AUX_DECIMATE
                                       * float(args.redundancy_weight) * _l_red)
                        step_redundancy += _stat_t(
                            (_AUX_DECIMATE * _l_red).detach())
                # [kind=loss] x0f：频带能量对齐，重项(多级 WPT + collapse EMA)。
                # 每 _AUX_DECIMATE 个 micro 算一次；乘回 decimate 保梯度/日志口径。
                # [kind=metric] 紧随其后的 wpt_band_ratios 同频降频，已在 no_grad 内。
                if args.x0_fourier_loss > 0 and (micro % _AUX_DECIMATE == 0):
                    # 2026-11-29: 默认 WPT 局部频带 loss（逐 patch、逐通道），
                    # 彻底不走 FFT；设 SAKIKO_SPECTRUM_BACKEND=fft 才回退旧实现。
                    # 消融：fft=Baseline(FFT+Fourier)，dct=V1(DCT 路由+旧 Fourier)，
                    #       wpt=V2(DCT 路由+WPT 局部 loss，默认)。
                    if _SPECTRUM_BACKEND == 'wpt':
                        from wavelet_loss import x0_wavelet_band_loss
                        x0f_loss = x0_wavelet_band_loss(
                            _x0hat_freq, _x0_ref_freq,
                        weight=float(args.x0_fourier_loss),
                            levels=int(getattr(args, 'wpt_levels', 3)),
                            sigma=sigma, sigma_weighted=bool(args.fourier_sigma_weight),
                            collapse_alpha=float(getattr(args, 'wpt_collapse_alpha', 0.5)),
                            collapse_gain=float(getattr(args, 'wpt_collapse_gain', 2.0)),
                            collapse_grad_mode=str(getattr(args, 'wpt_collapse_mode', 'ema')),
                            collapse_ema_decay=float(getattr(args, 'wpt_collapse_ema_decay', 0.9)))
                    else:
                        x0f_loss = x0_fourier_band_loss(
                            _x0hat_freq, _x0_ref_freq,
                        weight=float(args.x0_fourier_loss),
                            sigma=sigma, sigma_weighted=bool(args.fourier_sigma_weight))
                    loss = loss + _AUX_DECIMATE * x0f_loss
                    step_x0f += _stat_t((_AUX_DECIMATE * x0f_loss).detach())
                    with torch.no_grad():
                        if _SPECTRUM_BACKEND == 'wpt':
                            from wavelet_loss import wpt_band_ratios
                            _br = wpt_band_ratios(
                                x0hat.detach().float().mean(dim=(1, 2)),
                                levels=int(getattr(args, 'wpt_levels', 3))).mean(dim=0)
                        else:
                            _br = x0_band_energy_ratios(x0hat.detach()).mean(dim=0)
                    step_x0f_low += _stat_t(_br[0] * _AUX_DECIMATE)
                    step_x0f_mid += _stat_t(_br[1] * _AUX_DECIMATE)
                    step_x0f_high += _stat_t(_br[2] * _AUX_DECIMATE)
                # 2026-11-30 阶段1最小拆分：独立 FFT / WPT 分支。
                # 只有显式传新权重才计算；legacy --x0-fourier-loss 路径完全不碰，
                # 因此 B0(全关) 与旧行为的唯一差别就是这两个 if 都不进。
                if args.x0_fft_loss > 0:
                    x0fft_loss = x0_fourier_band_loss(
                        _x0hat_freq, _x0_ref_freq, weight=float(args.x0_fft_loss),
                        sigma=sigma, sigma_weighted=bool(args.fourier_sigma_weight))
                    loss = loss + x0fft_loss
                    step_x0fft += _stat_t(x0fft_loss.detach())
                    step_x0fft_n += 1
                if args.x0_wpt_loss > 0:
                    from wavelet_loss import x0_wavelet_band_loss as _x0_wpt_loss_fn
                    x0wpt_loss = _x0_wpt_loss_fn(
                        _x0hat_freq, _x0_ref_freq, weight=float(args.x0_wpt_loss),
                        levels=int(getattr(args, 'wpt_levels', 3)),
                        sigma=sigma, sigma_weighted=bool(args.fourier_sigma_weight),
                        collapse_alpha=float(getattr(args, 'wpt_collapse_alpha', 0.5)),
                        collapse_gain=float(getattr(args, 'wpt_collapse_gain', 2.0)),
                        collapse_grad_mode=str(getattr(args, 'wpt_collapse_mode', 'ema')),
                        collapse_ema_decay=float(getattr(args, 'wpt_collapse_ema_decay', 0.9)))
                    loss = loss + x0wpt_loss
                    step_x0wpt += _stat_t(x0wpt_loss.detach())
                    step_x0wpt_n += 1
                if args.x0_dtcwpt_loss > 0:
                    from wavelet_loss import x0_dtcwpt_band_loss as _x0_dtc_loss_fn
                    x0dtc_loss = _x0_dtc_loss_fn(
                        _x0hat_freq, _x0_ref_freq, weight=float(args.x0_dtcwpt_loss),
                        levels=int(getattr(args, 'wpt_levels', 3)),
                        sigma=sigma, sigma_weighted=bool(args.fourier_sigma_weight),
                        collapse_alpha=float(getattr(args, 'wpt_collapse_alpha', 0.5)),
                        collapse_gain=float(getattr(args, 'wpt_collapse_gain', 2.0)),
                        collapse_grad_mode=str(getattr(args, 'wpt_collapse_mode', 'ema')),
                        collapse_ema_decay=float(getattr(args, 'wpt_collapse_ema_decay', 0.9)),
                        collapse_ema_key='dtcwpt',
                        shift=int(getattr(args, 'dtcwpt_shift', 1)))
                    loss = loss + x0dtc_loss
                    step_x0dtc += _stat_t(x0dtc_loss.detach())
                    step_x0dtc_n += 1
                # 2026-11-29 MRSE-UDiT / UAAP-UDiT：E6 可靠性监督 + E5 route-shift（隔步触发）
                # 二者共用同一套 e6/e5 loss，只是可靠性图来源与权重前缀不同。
                def _scale_e6_delta(maux, pref, every):
                    _acc = None
                    if not (maux and ("reliability" in maux)):
                        return None
                    if (int(step) % max(1, int(every))) != 0:
                        return None
                    _r_map = maux["reliability"]                 # [B*T,1,Ht,Wt]
                    _w_c = float(getattr(args, f"{pref}_collapse_weight", 0.0))
                    _w_tv = float(getattr(args, f"{pref}_tv_weight", 0.0))
                    _w_s = float(getattr(args, f"{pref}_shift_weight", 0.0))
                    if _w_c > 0:
                        from mrse_loss import e6_collapse_loss
                        from wavelet_loss import wpt_local_energy
                        # collapse map：预测 x0 的高频带占比低 = 结构塌陷
                        _be = wpt_local_energy(
                            x0hat.detach().float().mean(dim=2), levels=2)
                        _hi = None
                        for _k, _v in _be.items():
                            if sum(1 for _c in _k if _c != 'L') >= 1:
                                _hi = _v if _hi is None else _hi + _v
                        _cmap = (1.0 - _hi).unsqueeze(1) if _hi is not None else None
                        if _cmap is not None:
                            _acc = _w_c * e6_collapse_loss(_r_map, _cmap)
                    if _w_tv > 0:
                        from mrse_loss import e6_tv_loss
                        _d = _w_tv * e6_tv_loss(_r_map)
                        _acc = _d if _acc is None else _acc + _d
                    if _w_s > 0 and getattr(args, f"{pref}_shift_delta", None):
                        from mrse_loss import e5_route_shift_loss
                        _dy, _dx = [float(x) for x in getattr(args, f"{pref}_shift_delta")]
                        # 2026-12-01 1.3：真目标需要 R(T_dX)，即对平移后的输入
                        # 再做一次前向拿到的可靠性图。head 侧发布该键时直接用；
                        # 没有发布就整项跳过（e5 内部会告警一次），不再用
                        # 「同一张 R 图平移两次相减」的假项顶替。
                        _r_shift = (maux or {}).get("reliability_shifted")
                        if _r_shift is not None:
                            _d = _w_s * e5_route_shift_loss(
                                _r_map, _dy, _dx, reliability_shifted=_r_shift)
                            _acc = _d if _acc is None else _acc + _d
                    return _acc

                if bool(getattr(args, "mrse", False)):
                    _d = _scale_e6_delta(getattr(model, "_last_mrse_aux", None),
                                         "mrse", getattr(args, "mrse_every", 2))
                    if _d is not None:
                        loss = loss + _d
                if bool(getattr(args, "uaap", False)):
                    _d = _scale_e6_delta(getattr(model, "_last_uaap_aux", None),
                                         "uaap", getattr(args, "uaap_every", 2))
                    if _d is not None:
                        loss = loss + _d
                if args.band_heads and args.v_band_loss > 0:
                    # A3：监督 v_teacher=noise-x0 的三个频带残差。
                    # base 是未加三头前的完整 v（含高流/低频支路），
                    # 所以 target_res = v_teacher_band - base_band，三头之和精确补到 teacher。
                    _bh = getattr(model, "_last_band_heads_latent", None)
                    _bb = getattr(model, "_last_band_base_v_latent", None)
                    if _bh is None or _bb is None:
                        raise RuntimeError(
                            "--band-heads 已开，但模型没有返回 _last_band_heads_latent；"
                            "检查 FullGatedHead.enable_band_heads 与 UViT3D unpatchify")
                    _vt_l, _vt_m, _vt_h = split_frequency_bands(target.detach())
                    _bb_l, _bb_m, _bb_h = split_frequency_bands(_bb)

                    def _band_mse(pred_b, target_b):
                        rms = target_b.float().pow(2).mean(
                            dim=(1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)
                        return torch.nn.functional.mse_loss(
                            pred_b.float() / rms, target_b.float() / rms)

                    _bl = _band_mse(_bh[0], _vt_l - _bb_l)
                    _bm = _band_mse(_bh[1], _vt_m - _bb_m)
                    _bhh = _band_mse(_bh[2], _vt_h - _bb_h)
                    _vbl = args.v_band_loss * float(args.v_band_w_low) * _bl
                    _vbm = args.v_band_loss * float(args.v_band_w_mid) * _bm
                    _vbh = args.v_band_loss * float(args.v_band_w_high) * _bhh
                    loss = loss + _vbl + _vbm + _vbh
                    step_vbl += _stat_t(_bl.detach())
                    step_vbm += _stat_t(_bm.detach())
                    step_vbh += _stat_t(_bhh.detach())
                if args.band_head_lr and args.v_band_loss > 0:
                    # bandlr：low 是软直接预测（final_low = base_low + g*(head_low-base_low)），
                    # mid/high 是残差。监督对象仍是 v_teacher=noise-x0 的三频带残差；
                    # base 用 bandlr 叠加前的 v，low 对 base 做 detach，避免重复训主干低频。
                    _blh = getattr(model, "_last_bandlr_heads_latent", None)
                    _blb = getattr(model, "_last_bandlr_base_bands_latent", None)
                    if _blh is None or _blb is None:
                        raise RuntimeError(
                            "--band-head-lr 已开，但模型没有返回 "
                            "_last_bandlr_heads_latent/_last_bandlr_base_bands_latent；"
                            "检查 UViT3D 的 bandlr 接线")
                    _vt_l2, _vt_m2, _vt_h2 = split_frequency_bands(target.detach())

                    def _bl_mse(pred_b, target_b):
                        rms = target_b.float().pow(2).mean(
                            dim=(1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)
                        return torch.nn.functional.mse_loss(
                            pred_b.float() / rms, target_b.float() / rms)

                    _bl2 = _bl_mse(_blh[0], _vt_l2 - _blb[0])
                    _bm2 = _bl_mse(_blh[1], _vt_m2 - _blb[1])
                    _vbl2 = args.v_band_loss * float(args.v_band_w_low) * _bl2
                    _vbm2 = args.v_band_loss * float(args.v_band_w_mid) * _bm2
                    _vbh2 = _vbl2.new_zeros(())
                    if bool(getattr(getattr(model, "full_head", None),
                                    "enable_band_lr_high", False)):
                        _bh2 = _bl_mse(_blh[2], _vt_h2 - _blb[2])
                        _vbh2 = args.v_band_loss * float(args.v_band_w_high) * _bh2
                        step_vbh += _stat_t(_bh2.detach())
                    loss = loss + _vbl2 + _vbm2 + _vbh2
                    step_vbl += _stat_t(_bl2.detach())
                    step_vbm += _stat_t(_bm2.detach())
                    _sreg = getattr(model, "_last_bandlr_structure_reg", None)
                    if args.bandlr_structure_loss > 0 and _sreg is not None:
                        _sr = args.bandlr_structure_loss * _sreg
                        loss = loss + _sr
                        step_bsreg += _stat_t(_sr.detach())
                if (args.patch_mean_loss > 0 or args.anti_collapse > 0
                        or args.boundary_loss > 0 or args.patch_boundary_loss > 0
                        or args.channel_std_loss > 0 or args.psd_loss > 0
                        or args.flat_penalty > 0 or args.corr_loss > 0
                        or args.std_loss > 0 or args.local_contrast_loss > 0
                        or args.spectrum_loss > 0 or args.temporal_loss > 0
                        or args.frame_diff_ratio_loss > 0
                        or ("patch" in args._lag_set)
                        or ("fdiff" in args._lag_set)):
                    # token 均值/方差都按 2x2 patch 统计；patch mean 是 32px 方块的直接来源。
                    pph = int(model.cfg.patch_size[1])
                    ppw = int(model.cfg.patch_size[2])
                    B0, C0, T0, H0, W0 = xt.shape
                    # x0hat 已在上面按参数化分支正确计算：
                    # --predict-x0 时 x0hat=_pred_raw；否则 x0hat=xt-σ*v。
                    # 旧代码在此无条件用 v 公式覆盖，predict-x0 下 aux 全部统计错误对象。
                    if args.std_loss > 0:
                        # 全局 std 单边托底：只罚预测 std 低于干净 latent 的 0.95 倍，
                        # 不压已经偏高的方差，避免为了“匹配 std”把细节一起压灰。
                        sp_std = x0hat.std(dim=(1, 2, 3, 4))
                        st_std = x0.float().std(dim=(1, 2, 3, 4)).detach()
                        std_ratio = sp_std / (st_std + 1e-6)
                        std_loss = torch.relu(0.95 - std_ratio).pow(2).mean()
                        loss = loss + args.std_loss * std_loss
                        step_std += _stat_t(std_loss.detach())
                    pm_pred = x0hat.reshape(B0, C0, T0, H0 // pph, pph,
                                            W0 // ppw, ppw).mean(dim=(4, 6))
                    if args.corr_loss > 0:
                        # 与验收 score_latents 完全同一口径：相邻 patch-mean 的
                        # Pearson 相关，而不是旧实现里的通道向量余弦。旧口径
                        # 数学上优化不到 patch_mean_corr_h/w，已废弃。
                        model._last_corr_defect = patch_mean_pearson_corr_defect(pm_pred)
                        # _main_aux 在 fwd 后立刻快照，那时 corr 还没算；
                        # 这里必须回填，否则 3662 读到的永远是 None，corr 静默不进 loss。
                        _main_aux["corr"] = model._last_corr_defect
                    x0_r = x0.float().reshape(B0, C0, T0, H0 // pph, pph,
                                              W0 // ppw, ppw)
                    pm_tgt = x0_r.mean(dim=(4, 6))
                    if args.patch_mean_loss > 0:
                        patch_loss = torch.nn.functional.mse_loss(pm_pred, pm_tgt)
                        loss = loss + args.patch_mean_loss * patch_loss
                        step_patch += _stat_t(patch_loss.detach())
                    if args.local_contrast_loss > 0:
                        # patch 均值的一阶差分幅值：直接约束 32px 块之间的局部对比，
                        # 不要求整块均值对齐，避免 patch_mean MSE 把画面拉成常色块。
                        dp_h = (pm_pred[..., 1:, :] - pm_pred[..., :-1, :]).abs()
                        dt_h = (pm_tgt[..., 1:, :] - pm_tgt[..., :-1, :]).abs().detach()
                        dp_w = (pm_pred[..., :, 1:] - pm_pred[..., :, :-1]).abs()
                        dt_w = (pm_tgt[..., :, 1:] - pm_tgt[..., :, :-1]).abs().detach()
                        local_loss = 0.5 * (torch.nn.functional.l1_loss(dp_h, dt_h)
                                            + torch.nn.functional.l1_loss(dp_w, dt_w))
                        loss = loss + args.local_contrast_loss * local_loss
                        step_local += _stat_t(local_loss.detach())
                    if args.spectrum_loss > 0:
                        spec_loss = spectrum_shape_loss(x0hat, x0)
                        loss = loss + args.spectrum_loss * spec_loss
                        step_spec += _stat_t(spec_loss.detach())
                    if args.temporal_loss > 0 and x0hat.shape[2] > 1:
                        if getattr(args, "temporal_mode", "legacy") == "mdm":
                            from mdm_temporal import mdm_temporal_loss as _mdm_tl
                            temporal_loss, _mst = _mdm_tl(
                                x0hat, x0, _frame_valid, tv,
                                lambda_dir=args.mdm_lambda_dir,
                                lambda_mag=args.mdm_lambda_mag,
                                tau0=args.mdm_tau0, tau1=args.mdm_tau1,
                                w_motion=args.mdm_w_motion,
                                w_static=args.mdm_w_static,
                                w_detail=args.mdm_w_detail,
                                detail_sigma_pow=args.mdm_detail_sigma_pow)
                            step_mdir += _stat_t(_mst["dir"])
                            step_mmag += _stat_t(_mst["mag"])
                            step_mdet += _stat_t(_mst["detail"])
                            step_mwdet += _stat_t(_mst["w_detail"])
                            step_mfrac += _stat_t(_mst["motion_frac"])
                            step_lmotion += _stat_t(_mst["l_motion"])
                            step_lstatic += _stat_t(_mst["l_static"])
                        else:
                            # 旧式：整张 latent 帧差 L1——把「正确运动」和「少运动」
                            # 混为一谈，抹平帧间差即可降 loss，是过平滑嫌疑源。
                            td_p = x0hat[:, :, 1:] - x0hat[:, :, :-1]
                            td_t = x0[:, :, 1:] - x0[:, :, :-1]
                            # 2026-12-07 修复：_masked_mean_transition 按 dim=(1,2,3,4)
                            # 聚合，返回 [B] 而非标量；B>1 时 .reshape(()) 必崩
                            # （RuntimeError: shape '[]' invalid for input of size 2）。
                            # 此前 temporal_loss 默认 0 从不触发，开放后才暴露。
                            temporal_loss = _masked_mean_transition(
                                (td_p - td_t).abs(), _frame_valid).mean()
                        loss = loss + args.temporal_loss * temporal_loss
                        step_temporal += _stat_t(temporal_loss.detach())
                    if args.anti_collapse > 0 or "patch" in args._lag_set:
                        # 非对称防方块：32px 方块的判据不是“patch 均值方差低”，而是
                        # **patch 内细节方差低 + patch 边界跳变**。这里只惩罚前者：
                        # pred 的 patch 内 std 低于 target 才罚，高于 target 不罚。
                        # 不要求对齐 patch 均值，因此不是 patch-mean loss 的重复。
                        x0hat_r = x0hat.reshape(B0, C0, T0, H0 // pph, pph,
                                                W0 // ppw, ppw)
                        det_p = x0hat_r - x0hat_r.mean(dim=(4, 6), keepdim=True)
                        det_t = x0_r - x0_r.mean(dim=(4, 6), keepdim=True)
                        ratio = (det_p.std(dim=(4, 6)) /
                                 (det_t.std(dim=(4, 6)) + 1e-6))
                        anti_loss = torch.relu(0.85 - ratio).pow(2).mean()
                        loss = loss + args.anti_collapse * anti_loss
                        step_anti += _stat_t(anti_loss.detach())
                    if "patch" in args._lag_set:
                        # 自适应 λ：约束 c = patch_ratio - target >= 0。
                        # 与 anti_collapse 的“patch 内 std / target std”不同，
                        # 这里用全局 std 归一化，直接对应审计里的 patch_ratio。
                        _patch_inner = det_p.std(dim=(4, 6)).mean()
                        _patch_ratio = _patch_inner / (x0hat.float().std() + 1e-6)
                        _coef = lagrange_coef(
                            _lag_lam.get("patch", 0.0), _patch_ratio,
                            args.lagrange_patch_target, args.lagrange_kp,
                            args.lagrange_lambda_max)
                        _viol = torch.relu(
                            float(args.lagrange_patch_target) - _patch_ratio)
                        loss = loss + _coef * _viol
                        step_lag_patch += _stat_t(_viol.detach())
                        _lag_metrics["patch"] = float(_patch_ratio.detach())
                    if args.boundary_loss > 0:
                        # 32px 方块在 latent 上就是 2px patch 边界周期跳变。
                        # 只罚“接缝跳变 / 内部梯度”超过 margin 的部分；分母 detach，
                        # 梯度只经过接缝像素，不会为了降比值去平滑整块 latent。
                        # x0hat: [B,C,T,H,W]；别再把 T/H 当 H/W。
                        d_h = (x0hat[..., 1:, :] - x0hat[..., :-1, :]).abs()   # H 向差分
                        d_w = (x0hat[..., :, 1:] - x0hat[..., :, :-1]).abs()   # W 向差分
                        bh = d_h[..., 1::2, :].mean()
                        ih = d_h[..., 0::2, :].mean()
                        bw = d_w[..., :, 1::2].mean()
                        iw = d_w[..., :, 0::2].mean()
                        inner = (ih + iw).detach()
                        b_ratio = (bh + bw) / (inner + 1e-6)
                        bnd_loss = torch.relu(b_ratio - args.boundary_margin).pow(2)
                        loss = loss + args.boundary_loss * bnd_loss
                        step_boundary += _stat_t(bnd_loss.detach())
                    if args.patch_boundary_loss > 0:
                        # 32px 方块的核心是相邻 2x2 token 均值整块跳变，而不是块内像素。
                        # 以干净 x0 的同位置 patch 均值跳变为基准，只罚 pred 超出
                        # baseline×margin 的部分：真实边缘/纹理不会被强行抹平。
                        jp_h = (pm_pred[..., 1:, :] - pm_pred[..., :-1, :]).abs()
                        jp_w = (pm_pred[..., :, 1:] - pm_pred[..., :, :-1]).abs()
                        jt_h = (pm_tgt[..., 1:, :] - pm_tgt[..., :-1, :]).abs().detach()
                        jt_w = (pm_tgt[..., :, 1:] - pm_tgt[..., :, :-1]).abs().detach()
                        pb_h = torch.relu(
                            jp_h - args.patch_boundary_margin * jt_h - 1e-4).pow(2)
                        pb_w = torch.relu(
                            jp_w - args.patch_boundary_margin * jt_w - 1e-4).pow(2)
                        pb_loss = 0.5 * (pb_h.mean() + pb_w.mean())
                        loss = loss + args.patch_boundary_loss * pb_loss
                        step_patchbnd += _stat_t(pb_loss.detach())
                    if args.channel_std_loss > 0:
                        # 逐通道 std 匹配：全局 std 正常但通道塌缩时，VAE 解码会变糊/出网格。
                        # 只罚 pred 低于 target 的部分，避免把噪声当细节奖励。
                        ch_p = x0hat.std(dim=(2, 3, 4))
                        ch_t = x0.float().std(dim=(2, 3, 4)).detach()
                        ch_ratio = ch_p / (ch_t + 1e-6)
                        chstd_loss = torch.relu(
                            args.channel_std_target - ch_ratio).pow(2).mean()
                        loss = loss + args.channel_std_loss * chstd_loss
                        step_chstd += _stat_t(chstd_loss.detach())
                    if args.psd_loss > 0:
                        psd_loss = radial_psd_loss(x0hat, x0)
                        loss = loss + args.psd_loss * psd_loss
                        step_psd += _stat_t(psd_loss.detach())
                    if args.flat_penalty > 0:
                        # 呼应 4：flat_ratio 与 patch_within_std 同源，只罚
                        # “块内/块间 std 比”超过阈值，避免抬幅值时把画面碎成噪声。
                        fr = x0hat.float().reshape(
                            B0, C0, T0, H0 // pph, pph, W0 // ppw, ppw)
                        fr_within = fr.std(dim=(4, 6)).mean()
                        fr_mean = fr.mean(dim=(4, 6))
                        fr_between = fr_mean.std()
                        flat_ratio = fr_within / (fr_between + 1e-6)
                        flat_pen = torch.relu(flat_ratio - args.flat_target)
                        loss = loss + args.flat_penalty * flat_pen
                        step_flat += _stat_t(flat_ratio.detach())
                    if ((args.frame_diff_ratio_loss > 0
                         or "fdiff" in args._lag_set)
                        and x0hat.shape[2] > 1):
                        # 防帧复制：只罚“预测帧间变化显著小于真实”的单边比值，
                        # 不奖励比真实更剧烈的抖动，避免把噪声当运动。
                        _tdp = _masked_mean_transition(
                            (x0hat[:, :, 1:] - x0hat[:, :, :-1]).abs(), _frame_valid)
                        _tdt = _masked_mean_transition(
                            (x0[:, :, 1:] - x0[:, :, :-1]).abs(), _frame_valid).detach()
                        _fd_ratio = _tdp / (_tdt + 1e-6)
                        _fd_loss = torch.relu(
                            float(args.frame_diff_ratio_target) - _fd_ratio).pow(2).mean()
                        loss = loss + args.frame_diff_ratio_loss * _fd_loss
                        step_fdiff += _stat_t(_fd_loss.detach())
                        if "fdiff" in args._lag_set:
                            _fd_coef = lagrange_coef(
                                _lag_lam.get("fdiff", 0.0), _fd_ratio.mean(),
                                args.lagrange_fdiff_target, args.lagrange_kp,
                                args.lagrange_lambda_max)
                            _fd_viol = torch.relu(
                                float(args.lagrange_fdiff_target) - _fd_ratio).mean()
                            loss = loss + _fd_coef * _fd_viol
                            step_lag_fdiff += _stat_t(_fd_viol.detach())
                            _lag_metrics["fdiff"] = float(_fd_ratio.mean().detach())
                # ===== 2026-11-29 效果栈引导层 + 兜底层 =====
                if (float(args.hi_lowfreq_loss) > 0
                        or float(args.multiscale_anti) > 0
                        or float(args.antigrid_fft_loss) > 0):
                    # 约束退火：辅助正则权重从 1 线性衰减到 anneal_min
                    _anneal = 1.0
                    if args.constraint_anneal:
                        _a0 = float(args.constraint_anneal_start)
                        _a1 = float(args.constraint_anneal_end)
                        _amin = float(args.constraint_anneal_min)
                        if step >= _a1:
                            _anneal = _amin
                        elif step > _a0 and _a1 > _a0:
                            _anneal = 1.0 - (1.0 - _amin) * (step - _a0) / (_a1 - _a0)
                    _B, _C, _T, _H, _W = x0hat.shape
                    _hi_sigma = float(args.hi_lowfreq_sigma)
                    _hi_sel = _sig_flat >= _hi_sigma
                    _has_hi = bool(_hi_sel.any())
                    # 1) 高σ低频约束：高σ时先对齐全局大结构，不纠结细节
                    if float(args.hi_lowfreq_loss) > 0 and _has_hi:
                        _k = int(args.hi_lowfreq_kernel)
                        _pad = _k // 2
                        # 3D avg_pool 近似高斯模糊（T 维 kernel=1 保持帧独立）
                        _bp = torch.nn.functional.avg_pool3d(
                            x0hat.float(), kernel_size=(1, _k, _k),
                            stride=1, padding=(0, _pad, _pad), count_include_pad=True)
                        _bt = torch.nn.functional.avg_pool3d(
                            x0.float().detach(), kernel_size=(1, _k, _k),
                            stride=1, padding=(0, _pad, _pad), count_include_pad=True)
                        _lf_se = (_bp - _bt).pow(2).flatten(1).mean(dim=1)
                        _lf_loss = _anneal * float(args.hi_lowfreq_loss) * (_lf_se[_hi_sel]).mean()
                        loss = loss + _lf_loss
                        step_hi_lowfreq += _stat_t(_lf_loss.detach())
                    # 2) 多尺度 anti-collapse：1/2、1/4 分辨率补 patch 方差惩罚
                    if (float(args.multiscale_anti) > 0
                            and int(args.msanti_every) > 0
                            and step % int(args.msanti_every) == 0):
                        _ms_loss_acc = 0.0
                        for _scale in (2, 4):
                            if getattr(args, 'msanti_lwt', False):
                                _lv = int(math.log2(int(_scale)))
                                _hp = _lwt_ll(x0hat.float(), _lv)
                                _ht = _lwt_ll(x0.float().detach(), _lv)
                            else:
                                _hp = torch.nn.functional.avg_pool3d(
                                    x0hat.float(), kernel_size=(1, _scale, _scale),
                                    stride=(1, _scale, _scale))
                                _ht = torch.nn.functional.avg_pool3d(
                                    x0.float().detach(), kernel_size=(1, _scale, _scale),
                                    stride=(1, _scale, _scale))
                            # 多尺度 anti-collapse：池化缩略图上直接算 2×2 局部方差
                            # 与全局方差的比值；取偶数尺寸部分，避免整除报错。
                            _hh = _hp.shape[3] - (_hp.shape[3] % 2)
                            _hw = _hp.shape[4] - (_hp.shape[4] % 2)
                            if _hh < 2 or _hw < 2:
                                continue
                            _hp2 = _hp[..., :_hh, :_hw]
                            _ht2 = _ht[..., :_hh, :_hw]
                            _pr = _hp2.reshape(_B, _C, _T, _hh // 2, 2, _hw // 2, 2)
                            _pd = _pr.std(dim=(4, 6)).mean()
                            _tr = _ht2.reshape(_B, _C, _T, _hh // 2, 2, _hw // 2, 2)
                            _td = _tr.std(dim=(4, 6)).mean().detach()
                            _ratio_p = _pd / (_hp2.std() + 1e-8)
                            _ratio_t = _td / (_ht2.std() + 1e-8)
                            _ms_loss_acc = _ms_loss_acc + 0.5 * torch.nn.functional.mse_loss(
                                _ratio_p, _ratio_t)
                        _ms_anti_loss = _anneal * float(args.multiscale_anti) * _ms_loss_acc
                        loss = loss + _ms_anti_loss
                        step_ms_anti += _stat_t(_ms_anti_loss.detach())
                    # 3) 频域反网格。2026-11-29 优化：
                    #    - 通道维先 mean（48→1，周期伪影通道间高度相关），计算量降 48×
                    #    - method=dct: DCT-II 纯实数 matmul 中频环带（旧行为，默认）
                    #    - method=wpt: 自包含 lifting Haar 小波包高频带能量（零依赖）
                    #    - 只在 step % antigrid_every == 0 触发（隔步）
                    if (float(args.antigrid_fft_loss) > 0 and _has_hi
                            and int(args.antigrid_every) > 0
                            and step % int(args.antigrid_every) == 0):
                        _lum = x0hat.float().mean(dim=(1, 2))  # [B,H,W] 亮度近似
                        if getattr(args, 'antigrid_method', 'dct') == 'wpt':
                            _peak = wpt_antigrid_loss(
                                _lum, levels=int(getattr(args, 'antigrid_wpt_levels', 3)))
                        else:
                            _coef = dct2_matmul(_lum).abs()
                            _fy = torch.arange(_H, device=device, dtype=torch.float32)
                            _fx = torch.arange(_W, device=device, dtype=torch.float32)
                            _rad = (_fy.view(1, -1, 1) ** 2 + _fx.view(1, 1, -1) ** 2).sqrt()
                            _rad = _rad / max(_H, _W)
                            _mid = (_rad > 0.15) & (_rad < 0.45)  # 中高频网格带
                            _peak = (_coef * _mid).mean()
                        _ag_loss = _anneal * float(args.antigrid_fft_loss) * _peak
                        loss = loss + _ag_loss
                        step_antigrid += _stat_t(_ag_loss.detach())
                if (args.shortcut_audit_every > 0
                        and step % int(args.shortcut_audit_every) == 0):
                    # no-grad 偷懒审计：不改 loss，只把“patch 内细节 / 帧复制 /
                    # 高频塌缩”三个最容易骗过 lap/edge 的捷径钉在日志里。
                    with torch.no_grad():
                        _pph = int(model.cfg.patch_size[1])
                        _ppw = int(model.cfg.patch_size[2])
                        _B, _C, _T, _H, _W = x0hat.shape
                        _pr = x0hat.float().reshape(
                            _B, _C, _T, _H // _pph, _pph, _W // _ppw, _ppw)
                        _pd = _pr - _pr.mean(dim=(4, 6), keepdim=True)
                        _tr = x0.float().reshape(
                            _B, _C, _T, _H // _pph, _pph, _W // _ppw, _ppw)
                        _td = _tr - _tr.mean(dim=(4, 6), keepdim=True)
                        _patch_ratio = float(
                            _pd.std(dim=(4, 6)).mean() /
                            (x0hat.float().std() + 1e-12))
                        _hf_ratio = float(
                            _pd.std(dim=(4, 6)).mean() /
                            (_td.std(dim=(4, 6)).mean() + 1e-12))
                        _fd_ratio_audit = 0.0
                        if _T > 1:
                            _tdp = (x0hat[:, :, 1:] - x0hat[:, :, :-1]).abs().mean()
                            _tdt = (x0[:, :, 1:] - x0[:, :, :-1]).abs().mean()
                            _fd_ratio_audit = float(_tdp / (_tdt + 1e-6))
                        _bad = []
                        if _patch_ratio < float(args.shortcut_min_patch_ratio):
                            _bad.append(f"patch_ratio={_patch_ratio:.3f}<"
                                        f"{args.shortcut_min_patch_ratio:.3f}")
                        if _T > 1 and _fd_ratio_audit < float(args.shortcut_min_frame_diff_ratio):
                            _bad.append(f"frame_diff={_fd_ratio_audit:.3f}<"
                                        f"{args.shortcut_min_frame_diff_ratio:.3f}")
                        if _hf_ratio < float(args.shortcut_min_hf_ratio):
                            _bad.append(f"hf_ratio={_hf_ratio:.3f}<"
                                        f"{args.shortcut_min_hf_ratio:.3f}")
                        _msg = (f"[shortcut-audit] step={step} "
                                f"patch_ratio={_patch_ratio:.4f} "
                                f"hf_ratio={_hf_ratio:.4f} "
                                f"frame_diff={_fd_ratio_audit:.4f}")
                        if _bad:
                            _msg += " WARN " + " ".join(_bad)
                            print(_msg, flush=True)
                            if (args.shortcut_hard_fail
                                    and step >= int(args.shortcut_audit_warmup)):
                                raise RuntimeError(
                                    "[shortcut-audit][HARD-FAIL] " + " ".join(_bad))
                        else:
                            print(_msg + " OK", flush=True)
                if args.detail_aux > 0:
                    dv = getattr(getattr(model, "head", None), "_last_detail_v", None)
                    if dv is not None:
                        # detail 支路独立监督：detail 的速度贡献 dv 对应 x0 的
                        # -sigma*dv；只监督 patch 内高频残差，不抢主头的低频均值。
                        B1, C1, T1, H1, W1 = x0.shape
                        pph1 = int(model.cfg.patch_size[1])
                        ppw1 = int(model.cfg.patch_size[2])
                        x0r = x0.float().reshape(
                            B1, C1, T1, H1 // pph1, pph1, W1 // ppw1, ppw1)
                        hf_t = x0r - x0r.mean(dim=(4, 6), keepdim=True)
                        dx0 = (-tv.float() * dv.float()).reshape(
                            B1, C1, T1, H1 // pph1, pph1, W1 // ppw1, ppw1)
                        hf_p = dx0 - dx0.mean(dim=(4, 6), keepdim=True)
                        detail_loss = torch.nn.functional.mse_loss(hf_p, hf_t)
                        loss = loss + args.detail_aux * detail_loss
                        step_detail += _stat_t(detail_loss.detach())
                if getattr(args, "gspx_aux_weight", 0.0) > 0:
                    _gaux = _main_aux.get("gspx")
                    if _gaux is not None:
                        loss = loss + float(args.gspx_aux_weight) * _gaux
                        step_gspx += _stat_t(_gaux.detach())
                if getattr(args, "spb_aux_weight", 0.0) > 0:
                    _spb_aux = _main_aux.get("spb")
                    if _spb_aux is not None:
                        loss = loss + float(args.spb_aux_weight) * _spb_aux
                        step_spb += _stat_t(_spb_aux.detach())
                # ---- S 分支存活损失：贡献比软上下界 + 门稳定项 ----
                if args.viability_weight > 0 or args.gate_stab_weight > 0:
                    _uni = getattr(model, "sds_unify", None)
                    if _uni is not None:
                        from helios_sds import s_branch_viability
                        _lv, _lg, _vst = s_branch_viability(
                            _uni, args.viability_rho_min, args.viability_rho_max,
                            args.gate_stab_target)
                        if _lv is not None:
                            # 参考基准用当前累计 loss（已含其它辅助项）的量级；
                            # 仅作辅助项是否喧宾夺主的代理，不参与生成目标。
                            _ref = loss.detach().abs().clamp_min(1e-8)
                            _wv, _wg = args.viability_weight, args.gate_stab_weight
                            _aux = _wv * _lv + _wg * _lg
                            _ratio = float((_aux.detach() / _ref))
                            if _ratio > args.viability_aux_ratio:
                                _sc = args.viability_aux_ratio / max(_ratio, 1e-8)
                                _wv *= _sc
                                _wg *= _sc
                                if "viability_ratio" not in _AUX_WARNED:
                                    _AUX_WARNED.add("viability_ratio")
                                    print(f"[viability][warn] aux/main 比 "
                                          f"{_ratio:.2f} 超阈值 "
                                          f"{args.viability_aux_ratio}，本步权重按 "
                                          f"{_sc:.2f} 下调", flush=True)
                            loss = loss + _wv * _lv + _wg * _lg
                            step_viab += _stat_t(_lv.detach())
                            step_gstab += _stat_t(_lg.detach())
                            step_rho += _stat_t(_vst["rho"])
                            step_vlo += _stat_t(_vst["lo"])
                            step_vhi += _stat_t(_vst["hi"])
                # 2026-12-07 EBM 四能量对比 loss 接线：此前 _last_ebm_aux 只写不读。
                # 正样本=真实 s/r，负样本=r 加噪/错批，能量头只在 loss 里用、不进主前向。
                if _ebm_energy_w > 0:
                    _ebm_aux = _main_aux.get("ebm_energy")
                    if _ebm_aux is not None:
                        loss = loss + _ebm_energy_w * _ebm_aux
                        step_ebm_energy += _stat_t(_ebm_aux.detach())
                if args.frame_aux > 0:
                    faux = _main_aux["faux"]
                    if faux is not None:
                        loss = loss + args.frame_aux * faux
                        step_frame += _stat_t(faux.detach())
                if args.syntax_aux_weight > 0:
                    syn_aux = _main_aux.get("syntax")
                    if syn_aux is not None:
                        loss = loss + args.syntax_aux_weight * syn_aux
                        step_syn += _stat_t(syn_aux.detach())
                if args.token_bd_loss > 0:
                    tbd = _main_aux["tbd"]
                    if tbd is not None:
                        loss = loss + args.token_bd_loss * tbd
                        step_tokenbd += _stat_t(tbd.detach())
                        if args.token_bd_floor > 0 and args.token_bd_floor_loss > 0:
                            tbdf = torch.relu(tbd.new_tensor(args.token_bd_floor) - tbd)
                            loss = loss + args.token_bd_floor_loss * tbdf
                            step_tbdf += _stat_t(tbdf.detach())
                if args.corr_loss > 0:
                    corr_defect = _main_aux["corr"]
                    if corr_defect is not None:
                        # P0 回归封死：这里只能单边惩罚“相关性不足”。
                        # 旧实现 relu(target_min - defect) 会给高相关输出正惩罚，
                        # 直接把 patch_between 从 0.978 往错误区间下拉。
                        corr_pen = corr_defect_penalty(corr_defect, args.corr_target_max)
                        base_cw = (args.corr_warmup_weight
                                   if step <= args.rms_warmup_until else args.corr_loss)
                        cw = corr_defect.new_tensor(base_cw)
                        # sigma 门控：sigma=1 时只保留 10%，低 sigma 结构成形
                        # 后才全权重拉 patch 相关。避免高噪声步把 x0hat 往常量压。
                        _sig_frames = sigma.reshape(-1).repeat_interleave(xt.shape[2]).float()
                        cw = cw * (0.10 + 0.90 * (1.0 - _sig_frames).mean())
                        out_rms = _main_aux["rms"]
                        rms_tgt = _main_aux["rtgt"]
                        if (args.corr_amp_gate > 0 and out_rms is not None
                                and rms_tgt is not None):
                            # 呼应 3：幅值低于目标 -> sigmoid<0.5，corr 自动让路；
                            # 幅值达标 -> 权重回到 base 附近，专注拉相关性。
                            cw = cw * torch.sigmoid(
                                args.corr_amp_gate * (out_rms - rms_tgt))
                        loss = loss + cw * corr_pen
                        step_corr += _stat_t(corr_defect.detach())
                        step_corr_pen += _stat_t(corr_pen.detach())
                        step_corr_w += _stat_t(cw.detach())
                if args.vmag_loss > 0:
                    vmag = _main_aux["vmag"]
                    if vmag is not None:
                        rms_w = (args.rms_warmup_weight
                                 if step <= args.rms_warmup_until else args.vmag_loss)
                        loss = loss + rms_w * vmag
                        step_vmag += _stat_t(vmag.detach())
                        step_rms_w += _stat_t(rms_w)
                fh_reg = getattr(model, "full_head", None)
                if fh_reg is not None:
                    sreg = getattr(fh_reg, "_last_scale_t_reg", None)
                    if sreg is not None:
                        loss = loss + sreg
                        step_scale_reg += _stat_t(sreg.detach())
                    pl2 = getattr(fh_reg, "_last_pre_proj_l2", None)
                    if pl2 is not None:
                        loss = loss + pl2
                        step_pre_l2 += _stat_t(pl2.detach())
                if args.skip_reg > 0:
                    skips = getattr(model, "skips", None) or []
                    if skips:
                        # 单边弱正则：alpha>target 才罚，目标 0.95；仍允许模型
                        # 在需要时把个别 skip 学得更低，不强行统一关死。
                        a = torch.stack([s.alpha.float().mean() for s in skips])
                        skip_pen = torch.relu(a - args.skip_reg_target).mean()
                        loss = loss + args.skip_reg * skip_pen
                        step_skipreg += _stat_t(skip_pen.detach())
                if prof_on:
                    torch.cuda.synchronize()
                    prof["aux"] += time.time() - prof_t0
                    prof_t0 = time.time()
                step_zero += _stat_t(torch.nn.functional.mse_loss(
                    torch.zeros_like(target), target).detach())
                with torch.no_grad():
                    # 统一口径：cos 必须比较「同一参数化的预测」和「同一参数化的目标」。
                    # predict-x0 时 pred 是 x0，而 target 是 v=noise-x0；直接比 pred/target
                    # 会得到负 cos（2026-11-27 实测 step200 cos=-0.35，纯属口径错）。
                    # 这里在 x0 模式下改用 v_pred=(xt-x0hat)/σ 与 target(v) 比。
                    _cos_pred = v_pred.float() if args.predict_x0 else pred.float()
                    step_cos += _stat_t(_masked_cos_x0(
                        _cos_pred.float(), target.float(), _frame_valid).mean())
                    # 去 DC 后的 cos：把每样本全局均值减掉再算，专门暴露
                    # “cos 很高但其实只对齐了亮度常数”的假阳性。
                    _pd = _cos_pred - _cos_pred.mean(dim=(1, 2, 3, 4), keepdim=True)
                    _td = target.float() - target.float().mean(dim=(1, 2, 3, 4), keepdim=True)
                    step_cos_dc += _stat_t(torch.nn.functional.cosine_similarity(
                        _pd.flatten(1), _td.flatten(1), dim=1).mean())
                if _task_stats is not None and _prior_task_label is not None:
                    from dual_prior_tasks import PriorTask as _PT
                    _task_stats.record(
                        _PT(_prior_task_label), float(loss.detach()),
                        sigma.detach().float().reshape(-1).tolist())
                if not torch.isfinite(loss):
                    print(f"[EXPLODE] step {step} loss 非有限，跳过 micro", flush=True)
                    if os.environ.get("NAN_DIAG") == "1":
                        # 扫描当前 micro 的所有局部张量，找出最先非有限的 loss 分量。
                        bad_loc = []
                        for nm, val in list(locals().items()):
                            if torch.is_tensor(val) and not torch.isfinite(val.detach()).all():
                                bad_loc.append((nm, tuple(val.shape),
                                                int((~torch.isfinite(val.detach())).sum())))
                        print(f"[NAN-DIAG-LOSS] step={step} micro={micro} "
                              f"sigma={float(sigma.detach().float().mean()):.4f} "
                              f"loss={float(loss.detach()):.4f} bad_locals={len(bad_loc)} "
                              f"first={bad_loc[:15]}", flush=True)
                    if _env_flag("NAN_HALT", True):
                        # 2026-12-07：单个 micro 的 NaN 先 skip；连续 3 次才 halt。
                        # 回滚：NAN_HALT_STREAK=1 恢复"一次就停"的旧行为。
                        _lnf_streak += 1
                        _lim = int(os.environ.get("NAN_HALT_STREAK", "3"))
                        if _lnf_streak >= max(1, _lim):
                            _nan_halt(step, "loss_nonfinite",
                                      f"micro={micro} sigma={float(sigma.detach().float().mean()):.4f} "
                                      f"streak={_lnf_streak}", samplers)
                        else:
                            print(f"[EXPLODE] step {step} micro {micro} loss 非有限"
                                  f"（第 {_lnf_streak}/{max(1, _lim)} 次连续），"
                                  f"skip 该 micro 继续", flush=True)
                    opt.zero_grad(set_to_none=True)
                    if opt_gate is not None:
                        opt_gate.zero_grad(set_to_none=True)
                    continue
                # 本 micro loss 有限：清空"连续 NaN micro"计数
                _lnf_streak = 0
                if os.environ.get("SAKIKO_MEM_TRACE") == "1":
                    print(f"[memtrace] step={step} micro={micro} before_bwd "
                          f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.3f}GB "
                          f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GB", flush=True)
                if (args.hi_grad_clip > 0 and _x0_loss_hi is not None
                        and bool(_hi_mask.any())):
                    # 梯度竞争保护：高σ x0 分支先单独 backward 并做一次全局范数
                    # clip，再回传其余损失。主干最终仍受总 grad-clip 约束。
                    # F3: 早期 clip 只做保护上限，不再用小于总 clip 的值系统性缩小
                    # 高σ分支；高σ学习强度由 x0-high-sigma-weight / Min-SNR 显式控制。
                    (_x0_loss_hi / args.accum).backward(retain_graph=True)
                    _hi_clip_cap = max(float(args.hi_grad_clip),
                                       float(args.grad_clip))
                    _hi_gnorm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), _hi_clip_cap)
                    step_hi_gnorm = max(float(step_hi_gnorm), float(_hi_gnorm))
                    ((loss - _x0_loss_hi) / args.accum).backward()
                else:
                    (loss / args.accum).backward()
                if os.environ.get("SAKIKO_MEM_TRACE") == "1":
                    print(f"[memtrace] step={step} micro={micro} after_bwd "
                          f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.3f}GB "
                          f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GB", flush=True)
                if prof_on:
                    torch.cuda.synchronize()
                    prof["bwd"] += time.time() - prof_t0
                    prof_t0 = time.time()
                # 2026-12-10 显存修复（GC 引用者实测定位）：
                # sakiko 把两个 tap 张量挂在模块属性上，且**带梯度**，整步不释放：
                #   _last_clsc_feature (1,1344,3072) bf16 = 1.30GB
                #   _last_sds_render  (1,1344,2304) bf16 = 0.70GB
                # 反向已结束、图已释放，属性仍钉着 2.0GB 到优化器 step 之后，
                # 直接把峰值顶高 2GB（resident 11.32GB 里有 3.03GB 是这类"other"）。
                # _last_sds_render 在训练端从未被消费（只有 tools/*probe 读），纯泄漏。
                # 这里在反向结束后清空；训练端唯一消费者 _last_clsc_feature 在
                # 6486 行（建 loss 阶段）早已用完，清空不影响 loss/梯度。
                # 回滚：PYRAGATE_CLEAR_TAPS=0。
                if (str(os.environ.get("PYRAGATE_CLEAR_TAPS", "1")).strip().lower()
                        not in ("0", "false", "no", "off")):
                    for _tn in ("_last_clsc_feature", "_last_sds_render"):
                        if getattr(model, _tn, None) is not None:
                            setattr(model, _tn, None)
                if (os.environ.get("GSTEP_PROBE") == "1"
                        and not _DIAG_ONCE["probe"]):
                    _DIAG_ONCE["probe"] = True
                    # 2026-12-03 夜：gnorm 非有限但 bad_grad=0，说明单个梯度仍有限，
                    # 只是数值大到 fp32 平方和溢出。clip_grad_norm_ 与旧 dbg-grp
                    # 都用 fp32 平方和，自己也会溢出，因此报不出是哪一层。
                    # 这里用「abs-max + 缩放后的 L2」避免任何中间量溢出：
                    #   norm(g) = |g|max * ||g / |g|max||，除后每项 <=1，平方和不炸。
                    _g_rows = []
                    _g_grp = {}
                    _sig_mean = (float(sigma.detach().float().mean())
                                 if torch.is_tensor(sigma) else float("nan"))
                    for _pn, _pp in model.named_parameters():
                        _gg = _pp.grad
                        if _gg is None:
                            continue
                        _gf = _gg.detach().float()
                        _mx = float(_gf.abs().max())
                        if not math.isfinite(_mx):
                            _nr = float("inf")
                        elif _mx == 0.0:
                            _nr = 0.0
                        else:
                            _nr = _mx * float((_gf / _mx).norm())
                        _g_rows.append((_mx, _nr, _pn))
                        _grp = _pn.split(".", 1)[0]
                        _c_mx, _c_sq = _g_grp.get(_grp, (0.0, 0.0))
                        _g_grp[_grp] = (max(_c_mx, _mx), _c_sq + _nr * _nr)
                    _g_rows.sort(key=lambda r: (-(r[0] if math.isfinite(r[0])
                                                  else 1e300)))
                    _pmax = _g_rows[0][0] if _g_rows else 0.0
                    _tot = math.sqrt(sum(r[1] * r[1] for r in _g_rows
                                         if math.isfinite(r[1])))
                    print(f"[gstep] step={step} micro={micro} sig={_sig_mean:.4f} "
                          f"pmax={_pmax:.3e} tot={_tot:.4e} n={len(_g_rows)}",
                          flush=True)
                    if _pmax > float(os.environ.get("GSTEP_PROBE_TH", "1e4")):
                        for _mx, _nr, _pn in _g_rows[:12]:
                            print(f"[gstep]   |g|max={_mx:.3e} norm={_nr:.3e} {_pn}",
                                  flush=True)
                        for _grp, (_gmx, _gsq) in sorted(
                                _g_grp.items(),
                                key=lambda kv: -(kv[1][0] if math.isfinite(kv[1][0])
                                                 else 1e300))[:12]:
                            print(f"[gstep]   <grp> {_grp:20s} max={_gmx:.3e} "
                                  f"norm={_gsq ** 0.5:.3e}", flush=True)
                    # 一次性探针：首步跑完后只关逐参数读取；
                    # 绝不设 SAKIKO_NO_SYNC_FIX=1，否则廉价 device 同步也没了，
                    # ROCm bf16 竞态会立刻把 gnorm 打成 inf（r3 step26 实证）。
                    os.environ["GSTEP_PROBE"] = "0"
                    print("[diag-once] 逐参数梯度探针已执行并关闭；device 同步保留",
                          flush=True)
                if os.environ.get("SAKIKO_DEBUG_GRAD") and micro == 0:
                    pg = dict(model.named_parameters())
                    for nm in ("head.head.weight", "patchify.weight",
                               "enc_blocks.0.attn.qkv.weight"):
                        p = pg.get(nm)
                        gm = None if p is None or p.grad is None else float(p.grad.abs().max())
                        wm = None if p is None else float(p.detach().abs().max())
                        print(f"[dbg-grad] {nm} |w|={wm} |g|={gm}", flush=True)
                    # 2026-11-23：分组梯度范数（定位 gnorm 爆炸来自哪一段）
                    for pref in ("ada_embedder", "cond_proj", "patchify", "head",
                                 "enc_blocks.0.", "enc_blocks.11.", "bottleneck.0.",
                                 "dec_blocks.0.", "dec_blocks.11.", "skips.0.",
                                 "temporal_special", "spatial_special"):
                        gs = [p.grad for n, p in pg.items()
                              if n.startswith(pref) and p.grad is not None]
                        if not gs:
                            continue
                        tot = float(torch.sqrt(sum(g.float().pow(2).sum() for g in gs)))
                        print(f"[dbg-grp] {pref:18s} gnorm={tot:.3e} n={len(gs)}", flush=True)
                # 2026-12-04 梯度屏障（GRAD_BARRIER，默认关）：复刻 GSTEP_PROBE 里
                # 实证能消除尖峰的「逐张量 .float() 物化 + host 读取」动作，去掉
                # 诊断用的打印/字典/norm，只保留同步副作用。
                # 背景：4 次受控实验证明——开逐层探针(每 micro 对 1547 个 grad 做
                # float(t.abs().max())) 则 60 步 pmax 最大仅 4.78、零尖峰；
                # 不开则每 100~150 步 gnorm 冲到 1e7~1e17 并溢出成 inf。
                # 单个 torch.cuda.synchronize()（下方 sync fix）不足以替代：
                # .float() 是真实 kernel，强制 bf16 梯度物化落定，规避 ROCm bf16
                # 异步算子竞态。代价：逐张量 float 物化 kernel + 一次合并 D2H 取回，
                # 远小于回滚 100+ 步。SAKIKO_NO_SYNC_FIX=1 可整体关闭做受控复核。
                # 2026-12-06 18:50：梯度屏障必须每 micro 执行。
                # r4 只做一次屏障后 step116 的 pred (_pd) 直接变 nan（-loss_nonfinite）。
                # 真正贵的是 GSTEP_PROBE 的逐参数 D2H 读取；本屏障只在 GPU 上做
                # float 物化 + 一次合并 host 读取，历史稳态 3.3s/step，不是瓶颈。
                if (os.environ.get("GRAD_BARRIER", "0") == "1"
                        and os.environ.get("SAKIKO_NO_SYNC_FIX") != "1"
                        and torch.cuda.is_available()
                        and os.environ.get("GSTEP_PROBE") != "1"):
                    # 探针已开时它本身就在做同样的事，跳过避免重复开销。
                    # 2026-12-05 性能修正：原先每个参数都做 float(grad.float().abs().max())，
                    # 上千次阻塞 D2H 取回；这里保留逐张量 .float() 物化（强制 bf16 梯度
                    # 落定、规避 ROCm 异步竞态的关键动作），但 host 读取合并成一次：
                    # 各张量 max 先在 GPU 上归约，stack 后单次 .max() + float() 取回。
                    _bmax = []
                    for _bp in model.parameters():
                        _bg = _bp.grad
                        if _bg is not None:
                            _bmax.append(_bg.detach().float().abs().max())
                    if _bmax:
                        _ = float(torch.stack(_bmax).max())
                    if not _DIAG_ONCE["barrier"]:
                        _DIAG_ONCE["barrier"] = True
                        print("[diag-once] 逐参数梯度屏障每 micro 常驻（防 ROCm bf16 竞态）；"
                              "仅 GSTEP_PROBE 逐参数 D2H 诊断一次性化", flush=True)
                # viability 监控：S 投影 / 上采样门的组合反向梯度范数快照。
                # 这是主损失+辅助项合并后的梯度，不是按来源隔离的 aux 梯度；
                # 用于观察 S 链是否重新拿到有效更新，以及门梯度是否被辅助项主导。
                if args.viability_weight > 0 or args.gate_stab_weight > 0:
                    _uni = getattr(model, "sds_unify", None)
                    if _uni is not None:
                        # 2026-12-08：dual stream 默认删除 s_proj，viability 的
                        # S 投影梯度快照退化为 0（该路已不存在），门梯度照常统计。
                        _sp = getattr(_uni, "s_proj", None)
                        _wp = _sp.weight.grad if _sp is not None else None
                        step_vsproj_g += _stat_t(
                            _wp.detach().float().norm() if _wp is not None else 0.0)
                        _gg = _uni.gate.grad
                        step_vgate_g += _stat_t(
                            _gg.detach().float().norm() if _gg is not None else 0.0)
                step_loss += _stat_t(loss.detach())
                # 2026-12-03 NaN 时序修复：去掉大量 float(tensor) 同步后，异步算子
                # 暴露出对时序敏感的非有限输出（两次长跑分别 step2350/2500 NaN，
                # 而挂了逐模块 isfinite 探针的短跑反而存活）。这里每个 micro 反向后
                # 显式 device 同步一次，恢复原来的串行化；代价约 1~2ms/step。
                # SAKIKO_NO_SYNC_FIX=1 可关闭，供后续受控复核。
                if (os.environ.get("SAKIKO_NO_SYNC_FIX") != "1"
                        and torch.cuda.is_available()):
                    torch.cuda.synchronize()
            # A/C：final_proj 方向梯度若被压到极小值，预热段单层 boost；
            # 只对该层梯度乘系数，不污染主干 DiT。
            fh_boost = getattr(model, "full_head", None)
            if (fh_boost is not None and step <= args.final_grad_boost_until
                    and args.final_grad_boost > 0):
                fp = getattr(fh_boost, "final_proj", None)
                if fp is not None and fp.weight.grad is not None:
                    fg = float(fp.weight.grad.norm())
                    if fg < args.final_grad_min:
                        fp.weight.grad.mul_(args.final_grad_boost)
                        step_boosted = 1
            # 2026-12-03：注入模块梯度探针。用于区分"根本没被调用"（grad=None）
            # 与"调用了但被门控归零"（grad 全 0）。GRAD_PROBE=1 时只在首步打印。
            if (os.environ.get("GRAD_PROBE") == "1"
                    and step == start_step):
                for _pfx in ("plan_cond.", "nasr.", "spb.", "sds_hwm_bridge.",
                             "sr_shared_proj.", "text_state_proj."):
                    _none = _zero = _nz = 0
                    _tot = 0.0
                    _mx = 0.0
                    for _pn, _pp in model.named_parameters():
                        if not _pn.startswith(_pfx):
                            continue
                        if _pp.grad is None:
                            _none += 1
                            continue
                        _gv = float(_pp.grad.detach().float().norm())
                        if _gv == 0.0:
                            _zero += 1
                        else:
                            _nz += 1
                            _tot += _gv
                            _mx = max(_mx, _gv)
                    print(f"[grad-probe] {_pfx:22s} none={_none} zero={_zero} "
                          f"nonzero={_nz} sumnorm={_tot:.4e} maxnorm={_mx:.4e}",
                          flush=True)
            # 2026-12-04 止血：clip 之前先清掉瞬态 inf/NaN。ROCm bf16 异步竞态
            # 会让个别梯度瞬时非有限；若先算 clip_grad_norm_ 就直接 NAN-HALT
            # 并回滚 40~80 步。先钳成有限值后，大梯度由下面的 gnorm-skip 拦下，
            # 只损失当前一小步，权重不会被写坏。loss/weights 非有限仍走硬 halt。
            if _env_flag("GRAD_SANITIZE", True):
                _gcap = float(os.environ.get("GRAD_SANITIZE_CAP", "1e2"))
                for _p in model.parameters():
                    _g = _p.grad
                    if _g is None:
                        continue
                    torch.nan_to_num_(_g, nan=0.0, posinf=_gcap, neginf=-_gcap)
                    _g.clamp_(-_gcap, _gcap)
                # 2026-12-07 step863 rc=44 修复：sanitize 与 clip 之间必须 device 同步。
                # 现场证据：gnorm=inf 停机，但 NAN-DIAG bad_grad=0/bad_weight=0——
                # 钳制 kernel 尚未落定，clip_grad_norm_ 读到未钳制的瞬态 inf，
                # 等诊断读回时已修复，故看不到坏值。约 1~2ms/step。
                # 可回滚：SAKIKO_SANITIZE_SYNC=0 恢复旧行为（受控复核用）。
                if (os.environ.get("SAKIKO_SANITIZE_SYNC", "1") != "0"
                        and torch.cuda.is_available()):
                    torch.cuda.synchronize()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(getattr(args, "grad_clip", 1.0)))
            if prof_on:
                torch.cuda.synchronize()
                prof["clip"] += time.time() - prof_t0
                prof_t0 = time.time()
            # 一次 GPU→CPU 取回同时供有限性判断、阈值判断与日志使用
            # （原先 isfinite 的 bool 同步 + float(grad_norm) 是两次）。
            _gn = float(grad_norm)
            if not math.isfinite(_gn):
                print(f"[EXPLODE] step {step} gnorm 非有限，跳过更新", flush=True)
                if os.environ.get("NAN_DIAG") == "1":
                    # 定位首个非有限梯度来自哪个参数/权重，避免只看到 gnorm 数字。
                    bad_g, bad_w = [], []
                    for nm, p in model.named_parameters():
                        g = p.grad
                        if g is not None and not torch.isfinite(g).all():
                            bad_g.append((nm, tuple(g.shape),
                                          int((~torch.isfinite(g)).sum())))
                        if not torch.isfinite(p.detach()).all():
                            bad_w.append((nm, tuple(p.shape),
                                          int((~torch.isfinite(p.detach())).sum())))
                    print(f"[NAN-DIAG] step={step} micro={micro} bad_grad={len(bad_g)} "
                          f"first={bad_g[:8]} bad_weight={len(bad_w)} "
                          f"first_w={bad_w[:8]}", flush=True)
                if _env_flag("NAN_HALT", True):
                    # 2026-12-07：inf 型 gnorm 先 skip；连续 3 次才认作真坏死。
                    # 回滚：NAN_HALT_STREAK=1 恢复"一次就停"的旧行为。
                    _gnf_streak += 1
                    _lim = int(os.environ.get("NAN_HALT_STREAK", "3"))
                    if _gnf_streak >= max(1, _lim):
                        _nan_halt(step, "gnorm_nonfinite",
                                  f"gnorm={_gn} streak={_gnf_streak}", samplers)
                    else:
                        print(f"[EXPLODE] step {step} gnorm 非有限（第 {_gnf_streak}/"
                              f"{max(1, _lim)} 次连续），skip 本步继续", flush=True)
                opt.zero_grad(set_to_none=True)
                if opt_gate is not None:
                    opt_gate.zero_grad(set_to_none=True)
                continue
            # 走到这里说明 gnorm 有限：清空 inf 连续计数
            _gnf_streak = 0
            # 从头训练的前 N 步绕过尖峰跳过（默认 10，env=0 回滚）。
            # 注意只绕过「跳不跳」，不改变 clip_grad_norm_=1.0 与梯度清洗。
            _gn_warm_bypass = bool(_gn_warmup_active and step <= _gn_warmup_steps)
            # 尺度无关判据：loss 量级被 x0hp 抬高时，单看绝对 gnorm 会永远误报。
            # 只有「绝对阈值也超 + 相对 loss 也超」才跳；爆炸(gnorm/loss 极大)仍能拦。
            # ⚠ 2026-12-10 修正：原实现写成 `and not _gn_ratio_high`，语义正好反了
            #   （变成"比值小才跳"）。实测 step20 loss=9860/gnorm=2197/比值仅 0.22，
            #   属该配方下的**正常**大梯度，却被跳掉，20 步里 4 步白跑。
            #   正确口径：ratio_cap>0 时必须 ratio > cap 才允许跳（AND 语义）。
            # ⚠ 2026-12-10 第二处修正：分母不能用微批残值 `loss`。
            #   那个 `loss` 是**最后一个 micro 的单样本 loss**（σ 随机，实测在
            #   0.15~19431 之间跳），而真正的步均值 `step_loss /= accum` 在 8562 行
            #   才执行。用它当分母会打出 gnr=3022 这种垃圾值（loss=5918 却 gnr=3022），
            #   直接造成 4/20 步误跳。改用 step_loss/accum（与 8438 行 _cur_loss 同源）。
            _loss_scale = float(step_loss) / max(1, int(getattr(args, "accum", 1)))
            _gn_ratio = _gn / max(_loss_scale, 1e-6)
            _gn_ratio_ok = bool(_gn_ratio_cap <= 0 or _gn_ratio > _gn_ratio_cap)
            skip_update = bool(args.gnorm_skip > 0 and _gn > args.gnorm_skip
                               and not _gn_warm_bypass and _gn_ratio_ok)
            if skip_update:
                # 硬尖峰防护：这一小步的梯度方向不可信，不写进 Adafactor/AdamW 状态。
                _GUARD["last_skip_step"] = step
                print(f"[GNORM-SKIP] step {step} gnorm={_gn:.3f} "
                      f"> {args.gnorm_skip:.3f}，跳过 optimizer.step", flush=True)
                opt.zero_grad(set_to_none=True)
                if opt_gate is not None:
                    opt_gate.zero_grad(set_to_none=True)
            else:
                _ot = os.environ.get("OPT_TIMER") == "1"
                if _ot:
                    torch.cuda.synchronize()
                    _o0 = time.time()
                # ---- 2026-12-09 修复死代码：8bit 量化状态的安全阀 ----
                # 旧实现只查 state["row_var"]/["col_var"]，但 Adafactor8Bit 在
                # quantize=True + v_quant_type='al8' 时状态键是
                # row_var_q / row_var_scale / row_var_min_log（没有 fp32 row_var），
                # 实测 ckpt(step2968) 的 1778 个有状态张量全部如此 ⇒ 旧的两道保护
                # 对它们完全失效（只对 <min_8bit_size 的未量化小张量生效）。
                # 现统一走 a8bit_guard：fp32 键保持逐元素语义，8bit 键修
                # scale/min_log 的非有限块 + 可选块级方差下限。
                # 回滚：SAKIKO_ADAFACTOR_8BIT_GUARD=0（回到旧的两道死循环）。
                _a8g = _env_flag("SAKIKO_ADAFACTOR_8BIT_GUARD", True)
                _fg = _env_flag("SAKIKO_ADAFACTOR_FINITE_GUARD", True)
                if _a8g and (_fg or args.opt_var_floor > 0):
                    try:
                        from a8bit_guard import sanitize_optimizer as _a8_san
                    except ImportError:
                        from .a8bit_guard import sanitize_optimizer as _a8_san
                    # 零同步：计数累加到 GPU 标量，只在需要打印的步读回一次
                    if _a8_cnt is None or _a8_cnt.device != torch.device(
                            "cuda", torch.cuda.current_device()):
                        _a8_cnt = torch.zeros(2, dtype=torch.int64,
                                              device=torch.device("cuda",
                                                                  torch.cuda.current_device()))
                    _a8_san(opt,
                            eps2=float(args.opt_eps2),
                            var_floor=float(args.opt_var_floor) if _fg else 0.0,
                            log_floor=-126.0,
                            counter=_a8_cnt)
                    if step % 25 == 0:
                        _nf, _nl = (int(x) for x in _a8_cnt.tolist())
                        _a8_cnt.zero_()
                        if _nf:
                            print(f"[ADAFACTOR-FINITE-GUARD] 累计至 step={step} 修复非有限"
                                  f"二阶矩块={_nf}（8bit: scale=1/min_log=log2(eps2)；"
                                  f"fp32: 置 0）", flush=True)
                        if _nl:
                            print(f"[ADAFACTOR-VAR-FLOOR] 累计至 step={step} 抬升块级方差"
                                  f"下限块={_nl} floor={args.opt_var_floor:g}"
                                  f"（块级非逐元素等价，见 a8bit_guard 文档）", flush=True)
                elif not _a8g:
                    # 显式回滚路径：保留旧行为，便于 A/B 对照
                    if args.opt_var_floor > 0:
                        for _g in opt.param_groups:
                            for _p in _g["params"]:
                                _st = opt.state.get(_p)
                                if not _st:
                                    continue
                                for _k in ("row_var", "col_var"):
                                    _v = _st.get(_k)
                                    if torch.is_tensor(_v):
                                        _v.clamp_(min=float(args.opt_var_floor))
                    if _fg:
                        _n_fixed = 0
                        for _g in opt.param_groups:
                            for _p in _g["params"]:
                                _st = opt.state.get(_p)
                                if not _st:
                                    continue
                                for _k in ("row_var", "col_var"):
                                    _v = _st.get(_k)
                                    if torch.is_tensor(_v) and not bool(
                                            torch.isfinite(_v).all()):
                                        _n_fixed += int((~torch.isfinite(_v)).sum())
                                        torch.nan_to_num_(_v, nan=0.0, posinf=0.0,
                                                          neginf=0.0)
                        if _n_fixed:
                            print(f"[ADAFACTOR-FINITE-GUARD][legacy] step={step} "
                                  f"修复元素={_n_fixed}", flush=True)
                if _ot:
                    torch.cuda.synchronize()
                    _o1 = time.time()
                try:
                    if sr_master is not None and sr_master.enabled:
                        # 裁剪已作用在 bf16 梯度上；这里只做 fp32 拷贝，保证 clip 语义不变。
                        sr_master.pull_grad()
                    # 2026-12-10 显存打点：优化器 step 是峰值的主要来源，必须量到
                    # step 前/step 中峰值/step 后三段，否则只能猜。
                    _mt = os.environ.get("SAKIKO_MEM_TRACE") == "1"
                    if _mt:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        print(f"[memtrace] step={step} before_opt "
                              f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                              f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GB",
                              flush=True)
                    # 2026-12-10: 批量 factored（同 shape 分桶），数学逐位等价，
                    # 实测关 SR / 开 SR 单步 / 开 SR 8 步累积全部 0 差异。
                    if (_a8_fast_step is not None and _a8_batch_enabled()
                            and type(opt).__name__ == "Adafactor8Bit"):
                        _a8_fast_step(opt)
                    else:
                        opt.step()
                    if _mt:
                        torch.cuda.synchronize()
                        print(f"[memtrace] step={step} after_opt "
                              f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                              f"opt_peak={torch.cuda.max_memory_allocated()/2**30:.3f}GB "
                              f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GB",
                              flush=True)
                        if os.environ.get("SAKIKO_MEM_BREAKDOWN") == "1":
                            _pb = sum(p.numel() * p.element_size()
                                      for p in model.parameters())
                            _gb = sum(p.grad.numel() * p.grad.element_size()
                                      for p in model.parameters() if p.grad is not None)
                            _sb = 0
                            for _st in opt.state.values():
                                for _v in _st.values():
                                    if torch.is_tensor(_v):
                                        _sb += _v.numel() * _v.element_size()
                            _sbg = 0
                            if opt_gate is not None:
                                for _st in opt_gate.state.values():
                                    for _v in _st.values():
                                        if torch.is_tensor(_v):
                                            _sbg += _v.numel() * _v.element_size()
                            _tot = torch.cuda.memory_allocated()
                            print(f"[membreak] param={_pb/2**30:.3f}GB "
                                  f"grad={_gb/2**30:.3f}GB "
                                  f"opt_state={_sb/2**30:.3f}GB "
                                  f"gate_state={_sbg/2**30:.3f}GB "
                                  f"total={_tot/2**30:.3f}GB "
                                  f"other={(_tot-_pb-_gb-_sb-_sbg)/2**30:.3f}GB",
                                  flush=True)
                        if os.environ.get("SAKIKO_MEM_BREAKDOWN") == "3":
                            # 验证「计算图被 Python 变量钉住」：删掉 loss 引用后
                            # 再量一次 allocated，若明显下降即为引用泄漏。
                            import gc as _gc3
                            _before = torch.cuda.memory_allocated() / 2**30
                            _gf = type(getattr(loss, "grad_fn", None)).__name__
                            print(f"[memfree] before={_before:.3f}GB "
                                  f"loss.grad_fn={_gf}", flush=True)
                            try:
                                del loss
                            except Exception:
                                pass
                            _gc3.collect()
                            torch.cuda.synchronize()
                            _after = torch.cuda.memory_allocated() / 2**30
                            print(f"[memfree] after_del={_after:.3f}GB "
                                  f"freed={_before - _after:.3f}GB", flush=True)
                        if os.environ.get("SAKIKO_MEM_BREAKDOWN") == "2":
                            # other 3.03GB 来源不明：按 shape 做一次 CUDA 张量普查，
                            # 用形状指纹认出是谁（缓存/影子模型/常驻 embedding）。
                            import gc as _gc
                            import collections as _col
                            _agg = _col.defaultdict(lambda: [0, 0])
                            for _o in _gc.get_objects():
                                try:
                                    if torch.is_tensor(_o) and _o.is_cuda:
                                        _k = tuple(_o.shape)
                                        _agg[_k][0] += 1
                                        _agg[_k][1] += _o.numel() * _o.element_size()
                                except Exception:
                                    continue
                            _top = sorted(_agg.items(), key=lambda kv: -kv[1][1])[:14]
                            print("[memcensus] top shapes:", flush=True)
                            for _k, (_c, _b) in _top:
                                print(f"    {str(_k):44s} n={_c:5d} {_b/2**30:.3f}GB",
                                      flush=True)
                            # 对最大的两个"非参数形状"补元数据，认出持有者
                            _probe = [k for k, _ in _top if len(k) == 3][:2]
                            for _k in _probe:
                                _objs = []
                                for _o in _gc.get_objects():
                                    try:
                                        if (torch.is_tensor(_o) and _o.is_cuda
                                                and tuple(_o.shape) == _k):
                                            _objs.append(_o)
                                    except Exception:
                                        continue
                                if not _objs:
                                    continue
                                _s = _objs[0]
                                _fns = _col.Counter(
                                    type(getattr(x, "grad_fn", None)).__name__
                                    for x in _objs)
                                print(f"[memcensus-meta] {_k} n={len(_objs)} "
                                      f"dtype={_s.dtype} req_grad={_s.requires_grad} "
                                      f"leaf={_s.is_leaf} grad_fn={dict(_fns)}",
                                      flush=True)
                                # 直接问 GC：谁在引用它（容器类型 + 若为 dict 的键）
                                _refs = _gc.get_referrers(_s)
                                _rt = _col.Counter()
                                for _r in _refs:
                                    if isinstance(_r, dict):
                                        _ks = [k for k, v in list(_r.items())[:200]
                                               if v is _s]
                                        _rt[f"dict:{_ks[:3]}"] += 1
                                    elif isinstance(_r, list):
                                        _rt["list"] += 1
                                    else:
                                        _rt[type(_r).__name__] += 1
                                print(f"[memcensus-ref] {_k} referrers={dict(_rt)}",
                                      flush=True)
                                # 上溯一层：list 持有者是谁（名字/类型/长度）
                                for _r in _refs:
                                    if isinstance(_r, list):
                                        print(f"[memcensus-ref2] list len={len(_r)} "
                                              f"head_types={[type(x).__name__ for x in _r[:3]]}",
                                              flush=True)
                                        _rr = _gc.get_referrers(_r)
                                        _rt2 = _col.Counter()
                                        for _x in _rr:
                                            if isinstance(_x, dict):
                                                _ks = [k for k, v in list(_x.items())[:400]
                                                       if v is _r]
                                                _rt2[f"dict:{_ks[:3]}"] += 1
                                            else:
                                                _rt2[type(_x).__name__] += 1
                                        print(f"[memcensus-ref2] parents={dict(_rt2)}",
                                              flush=True)
                    # 2026-12-09：区分「CPU 派发耗时」与「GPU 执行耗时」。
                    # 实测（隔离基准）opt.step() 100% 是 CPU 派发瓶颈：2113 个参数
                    # 逐张量 Python 循环，dispatch==total、GPU 尾部 0.000s。
                    # 这里在同步前打一个点，若 disp 远小于 total 说明训练里是 GPU 排队。
                    if _ot:
                        _o1b = time.time()
                except AssertionError as _ada_err:
                    # 2026-11-25: Adafactor 在多维梯度上要求 row_var/col_var；
                    # patch_mean 损失会激活此前无梯度的分支，先打印到底哪个张量
                    # 的状态不完整，避免只看到一行 assert。
                    print(f"[adafactor][fatal] {_ada_err}", flush=True)
                    for _n, _p in model.named_parameters():
                        if _p.grad is None:
                            continue
                        _st = opt.state.get(_p, {})
                        if _p.grad.ndim > 1 and ("row_var" not in _st or "col_var" not in _st):
                            print(f"[adafactor][bad] {_n} p={tuple(_p.shape)} "
                                  f"g={tuple(_p.grad.shape)} state={list(_st.keys())}", flush=True)
                    raise
                if _ot:
                    torch.cuda.synchronize()
                    _o2 = time.time()
                    print(f"[opt-split] step={step} dispatch(CPU)={_o1b-_o1:.3f}s "
                          f"gpu_tail={_o2-_o1b:.3f}s total={_o2-_o1:.3f}s "
                          f"cpu_ratio={(_o1b-_o1)/max(1e-6, _o2-_o1)*100:.1f}%", flush=True)
                if opt_gate is not None:
                    opt_gate.step()
                if sr_master is not None and sr_master.enabled:
                    # fp32 master -> bf16，随机舍入（无偏），把 0.29 个量子的位移保住
                    if step % sr_master.push_every == 0:
                        sr_master.push()
                if _grad_release:
                    # 所有消费者（主 opt / gate opt / sr_master）都已读完梯度，
                    # 立刻释放，避免 3.79GB bf16 grad 跨步常驻。
                    opt.zero_grad(set_to_none=True)
                    if opt_gate is not None:
                        opt_gate.zero_grad(set_to_none=True)
                    if os.environ.get("SAKIKO_MEM_TRACE") == "1":
                        torch.cuda.synchronize()
                        print(f"[memtrace] step={step} after_release "
                              f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                              f"peak={torch.cuda.max_memory_allocated()/2**30:.3f}GB "
                              f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GB",
                              flush=True)
                if (args._lag_set and not skip_update and _lag_metrics
                        and step % max(1, int(args.lagrange_update_every)) == 0):
                    # PI 的 I 项：优化器更新后按 EMA 违反量调 λ，λ 本身不反传。
                    # 双重保护：loss 尖峰跳过本次更新；正常更新再做相对涨幅帽。
                    _cur_loss = float(step_loss) / max(1, int(args.accum))
                    _spike_ratio = float(args.lagrange_spike_loss_ratio)
                    _spike = lagrange_spike_skip(
                        _cur_loss, _lag_prev_loss, ratio=_spike_ratio,
                        min_loss=float(args.lagrange_spike_min_loss))
                    if _spike:
                        _prev_loss_dbg = (float(_lag_prev_loss)
                                          if _lag_prev_loss is not None else float("nan"))
                        print(f"[lagrange][spike-skip] step={step} "
                              f"loss={_cur_loss:.5f} prev={_prev_loss_dbg:.5f} "
                              f"ratio={_spike_ratio:.2f}; 本次不更新 λ", flush=True)
                    else:
                        _capped = []
                        for _lk in args._lag_set:
                            if _lk not in _lag_metrics:
                                continue
                            _mv = float(_lag_metrics[_lk])
                            _ea = float(args.lagrange_ema)
                            _old = float(_lag_ema.get(_lk, _mv))
                            _ema_v = _ea * _old + (1.0 - _ea) * _mv
                            _lag_ema[_lk] = _ema_v
                            _tgt = {"patch": args.lagrange_patch_target,
                                    "hf": args.lagrange_hf_target,
                                    "fdiff": args.lagrange_fdiff_target}[_lk]
                            _err = max(0.0, float(_tgt) - _ema_v)
                            _prev_lam = float(_lag_lam[_lk])
                            _new_lam = lagrange_step(
                                _prev_lam, _err,
                                lr=float(args.lagrange_lr),
                                max_growth=float(args.lagrange_max_growth),
                                bootstrap=float(args.lagrange_bootstrap),
                                lam_max=float(args.lagrange_lambda_max))
                            _cand = _prev_lam + float(args.lagrange_lr) * _err
                            if (_new_lam + 1e-9 < _cand) and _prev_lam > 0:
                                _capped.append(_lk)
                            _lag_lam[_lk] = _new_lam
                            _lag_last[_lk] = (_mv, _ema_v)
                        _lmsg = " ".join(
                            f"{k}:lam={_lag_lam[k]:.3f},m={_lag_ema[k]:.3f}"
                            for k in sorted(args._lag_set) if k in _lag_ema)
                        _cmsg = f" capped={','.join(sorted(_capped))}" if _capped else ""
                        print(f"[lagrange] step={step} {_lmsg}{_cmsg}", flush=True)
                    _lag_prev_loss = (_cur_loss if math.isfinite(_cur_loss)
                                      else None)
                fh = getattr(model, "full_head", None)
                if fh is not None and hasattr(fh, "alpha"):
                    with torch.no_grad():
                        fh.alpha.data.clamp_min_(args.head_alpha_min)
                if fh is not None and hasattr(fh, "out_gain"):
                    with torch.no_grad():
                        fh.out_gain.data.clamp_min_(0.08)
                if fh is not None and hasattr(fh, "clamp_weights"):
                    fh.clamp_weights()
                if args.ema_decay > 0:
                    _ema_update(model, step, args.ema_decay, max(1, args.ema_every))
                _last_step_dur = time.time() - prof_step0
                if probe_log is not None:
                    probe_log.record_step(step, _last_step_dur,
                                          sr_master, model, skip_update)
                # 稳定段速度监控：前 _SPEED_WARMUP 步为冷启动，不计入、不汇报。
                if step >= start_step + _SPEED_WARMUP:
                    _speed_win.append(_last_step_dur)
                    if len(_speed_win) == _speed_win.maxlen:
                        _avg_dur = sum(_speed_win) / len(_speed_win)
                        _speed_stats["n"] += 1
                        _speed_stats["sum"] += _avg_dur
                        _speed_stats["max"] = max(_speed_stats["max"], _avg_dur)
                        if (_avg_dur > _SPEED_LIMIT
                                and step - _last_speed_alert_step >= 10):
                            _speed_stats["alerts"] += 1
                            _last_speed_alert_step = step
                            print(f"[SPEED-ALERT] step={step} "
                                  f"avg={_avg_dur:.2f}s/step "
                                  f"window={len(_speed_win)} > {_SPEED_LIMIT:.1f}s/step；"
                                  f"目标 2-3s/step，请检查 GPU/CPU 拖累进程", flush=True)
                if _ot:
                    torch.cuda.synchronize()
                    _o3 = time.time()
                    print(f"[opt-timer] step={step} varfloor={_o1-_o0:.3f}s "
                          f"adafactor={_o2-_o1:.3f}s adamw={_o3-_o2:.3f}s "
                          f"alloc={torch.cuda.memory_allocated()/2**30:.2f}GB "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
                if (args.weight_health_max > 0 and args.weight_check_every > 0
                        and step % args.weight_check_every == 0):
                    # 2026-12-03 通信优化：原先逐个参数 float(max) 是 1790 次同步。
                    # 先在 GPU 上聚合成一个标量张量，只在最后取回一次。
                    _names, _maxes = [], []
                    for _n, _p in model.named_parameters():
                        if not torch.is_tensor(_p):
                            continue
                        _names.append(_n)
                        _maxes.append(_p.detach().abs().max() if _p.numel()
                                      else _p.new_full((), 0.0))
                    _all_max = torch.stack(_maxes)
                    _bad_mask = ~torch.isfinite(_all_max)
                    _finite = torch.where(_bad_mask, torch.zeros_like(_all_max), _all_max)
                    _bad_idx = torch.nonzero(
                        _bad_mask | (_finite > float(args.weight_health_max))
                    ).flatten().tolist()
                    _bad_vals = _all_max[_bad_idx].tolist()
                    _bad = [(_names[i], _bad_vals[j])
                            for j, i in enumerate(_bad_idx)]
                    if _bad:
                        for _n, _mx in _bad[:8]:
                            print(f"[WEIGHT-HEALTH][fatal] {_n} max={_mx:.4g}", flush=True)
                        if _env_flag("NAN_HALT", True):
                            # 权重已被写坏：不能靠回滚内存修复，必须外层重载干净 ckpt。
                            # halt 不写盘、落账本、以专用码退出交给守护脚本回滚。
                            _nan_halt(step, "weight_health",
                                      f"bad={len(_bad)} first={_bad[0][0]}", samplers)
                        raise SystemExit(
                            f"权重健康检查失败 step={step}: {len(_bad)} 个张量超过 "
                            f"{args.weight_health_max}")
            if prof_on:
                torch.cuda.synchronize()
                prof["opt"] += time.time() - prof_t0
                prof_t0 = time.time()

            if (not _f5_done and args.freeze_spectral_after > 0
                    and step >= args.freeze_spectral_after):
                n = freeze_spectral_power_iteration(model)
                print(f"[init] F5 step {step} 冻结 {n} 处谱范数幂迭代", flush=True)
                _f5_done = True

            step_loss /= args.accum
            zero_running += step_zero / args.accum
            running += step_loss
            n_done += 1
            # 只有真正 optimizer.step 的步才算有效更新；skip 步不进 opt_avg，
            # 也不更新 best_loss，避免把“没更新模型”的采样方差当成进展。
            if not skip_update:
                running_applied += step_loss
                n_applied += 1
                best_loss = min(best_loss, step_loss)
            _TRAIN_STATE.clear()
            _TRAIN_STATE.update({
                "step": step,
                "sample_cursor": sample_cursor,
                "running": running,
                "best_loss": best_loss,
                "n_done": n_done,
                "n_applied": n_applied,
                "running_applied": running_applied,
                "zero_running": zero_running,
                # 2026-12-09 续训进度保真：把当前 lrr 与"已走到的有效步"落盘，
                # 下次 resume 时以此为下界，避免重启后 ramp 从 0.1 重爬造成假性退化。
                "last_lr_ramp": float(_lr_ramp),
                "applied_at_last_exit": int(n_applied),
            })
            if _task_stats is not None:
                _TRAIN_STATE["dual_prior_stats"] = _task_stats.snapshot()
                if step % max(1, int(getattr(args, "log_every", 20) or 20)) == 0:
                    _snap = _TRAIN_STATE["dual_prior_stats"]
                    print("[dual-prior] " + " | ".join(
                        f"{k}: n={v['samples']} loss={v['mean_microbatch_loss']}"
                        for k, v in _snap.items()), flush=True)
            if step == start_step or step % args.log_every == 0 or step == args.until_step:
                peak = torch.cuda.max_memory_allocated() / 1e9
                rms_now = getattr(model, "_last_out_rms", None)
                rms_tgt_now = getattr(model, "_last_rms_target", None)
                _fh_now = getattr(model, "full_head", None)
                hg_now = getattr(_fh_now, "_last_high_gate_mean", None)
                hr_now = getattr(_fh_now, "_last_high_rms", None)
                gb_now = getattr(_fh_now, "_last_gate_base", None)
                gt_now = getattr(_fh_now, "_last_gate_texture", None)
                rt_now = getattr(_fh_now, "_last_frame_residual", None)
                gg_now = getattr(_fh_now, "_last_gate_grid", None)
                dcg_now = getattr(_fh_now, "_last_dualact_dc", None)
                dcr_now = getattr(_fh_now, "_last_dualact_res", None)
                pnrz_now = getattr(_fh_now, "_last_patch_norm_rz", None)
                bcn_now = getattr(model, "_last_band_cond_norm", None)
                bhr_now = getattr(model, "_last_band_head_rms", None)
                if bhr_now is None:
                    bhr_now = getattr(_fh_now, "_last_band_head_rms", None)
                bhr_str = ("-" if bhr_now is None
                           else "/".join("%.2e" % x for x in bhr_now))
                print(f"[step {step:5d}] stage={spec.stage:24s} mode={spec.mode:8s} "
                      f"lr={lr_spec.lr * args.lr_scale * _lr_ramp:.2e} lrr={_lr_ramp:.2f} "
                      f"loss={step_loss:.5f} avg={running/n_done:.5f} "
                      f"opt_avg={running_applied/max(1,n_applied):.5f} applied={n_applied} "
                      f"zero_avg={zero_running/n_done:.5f} best={best_loss:.5f} "
                      f"cos={(step_cos/args.accum):+.4f} "
                      f"cosdc={(step_cos_dc/args.accum):+.4f} "
                      f"gnorm={float(grad_norm):.3f} skipped={int(skip_update)} "
                      f"warm={int(_gn_warm_bypass)} gnr={_gn_ratio:.3f} "
                      f"grcap={_gn_ratio_cap:g} "
                      f"peak={peak:.2f}GB spd={_last_step_dur:.2f}s "
                      f"{time.time()-t_start:.0f}s "
                      f"| pm={step_patch/args.accum:.5f} anti={step_anti/args.accum:.5f} "
                      f"det={step_detail/args.accum:.5f} faux={step_frame/args.accum:.5f} "
                      f"tbd={step_tokenbd/args.accum:.5f} tbdf={step_tbdf/args.accum:.5f} "
                      f"corr_defect={step_corr/args.accum:.5f} cpen={step_corr_pen/args.accum:.5f} "
                      f"cw={step_corr_w/args.accum:.5f} "
                      f"vmag={step_vmag/args.accum:.6f} rw={step_rms_w/args.accum:.4f} "
                      f"rms={(0.0 if rms_now is None else float(rms_now)):.4f} "
                      f"rtgt={(0.0 if rms_tgt_now is None else float(rms_tgt_now)):.4f} "
                      f"hg={(0.0 if hg_now is None else float(hg_now)):.4f} "
                      f"hr={(0.0 if hr_now is None else float(hr_now)):.4f} "
                      f"gb={(0.0 if gb_now is None else float(gb_now)):.4f} "
                      f"gt={(0.0 if gt_now is None else float(gt_now)):.4f} "
                      f"rt={(0.0 if rt_now is None else float(rt_now)):.4f} "
                      f"gg={(0.0 if gg_now is None else float(gg_now)):.4f} "
                      f"sreg={step_scale_reg/args.accum:.6f} pl2={step_pre_l2/args.accum:.6f} "
                      f"flat={step_flat/args.accum:.4f} std={step_std/args.accum:.5f} "
                      f"dc={step_dc/args.accum:.5f} sdreg={step_stdreg/args.accum:.5f} "
                      f"boost={step_boosted} "
                      f"sreg_skip={step_skipreg/args.accum:.5f} "
                      f"bnd={step_boundary/args.accum:.5f} pbnd={step_patchbnd/args.accum:.5f} "
                      f"psd={step_psd/args.accum:.5f} "
                      f"loc={step_local/args.accum:.5f} spt={step_spec/args.accum:.5f} "
                      f"tmp={step_temporal/args.accum:.5f} "
                      f"mdir={step_mdir/args.accum:.4f} mmag={step_mmag/args.accum:.4f} "
                      f"mdet={step_mdet/args.accum:.4f} mwd={step_mwdet/args.accum:.4f} "
                      f"mfr={step_mfrac/args.accum:.3f} "
                      f"lmot={step_lmotion/args.accum:.4f} lstt={step_lstatic/args.accum:.4f} "
                      f"fdiff={step_fdiff/args.accum:.5f} "
                      f"lagp={step_lag_patch/args.accum:.5f} "
                      f"lagh={step_lag_hf/args.accum:.5f} "
                      f"lagf={step_lag_fdiff/args.accum:.5f} "
                      f"msc={step_msc/args.accum:.5f} "
                      f"xlp={step_x0_lp/args.accum:.5f} "
                      f"vW={step_vw/args.accum:.5f} nsph={step_nsph/args.accum:.5f} "
                      f"nsS={step_nsph_scale/args.accum:.5f} fL={step_floss/args.accum:.5f} "
                      f"msnr={step_msnr/args.accum:.5f} hlf={step_hi_lowfreq/args.accum:.5f} "
                      f"msanti={step_ms_anti/args.accum:.5f} agfft={step_antigrid/args.accum:.5f} "
                      f"x0={step_x0/args.accum:.5f} x0hp={step_x0hp/args.accum:.5f} "
                      f"struct={step_structure/args.accum:.5f} "
                      f"semg={step_sem_gate/args.accum:.6f} "
                      f"s2nd={step_second_order/args.accum:.5f} "
                      f"clsc={step_clsc/args.accum:.5f} "
                      f"ebm={step_ebm_energy/args.accum:.5f} "
                      f"causal={step_causal/args.accum:.5f} "
                      f"redun={step_redundancy/args.accum:.5f} "
                      f"xcos={step_x0cos/args.accum:.5f} "
                      f"coarse={step_coarse/args.accum:.5f} "
                      f"repa={step_repa/args.accum:.5f} "
                      f"route={step_route/args.accum:.5f} "
                      f"bsasp={_bsa_st['sparsity']:.2f} "
                      f"bsakv={_bsa_st['kv_keep']:.2f} "
                      f"bsatau={_bsa_st['tau']:.2f} "
                      f"syn={step_syn/args.accum:.5f} "
                      f"gspx={step_gspx/args.accum:.5f} "
                      f"spb={step_spb/args.accum:.5f} "
                      f"viab={step_viab/args.accum:.5f} gstab={step_gstab/args.accum:.5f} "
                      f"rho={step_rho/args.accum:.4f} vlo={step_vlo/args.accum:.5f} "
                      f"vhi={step_vhi/args.accum:.5f} "
                      f"vg_sp={step_vsproj_g/args.accum:.3e} vg_gate={step_vgate_g/args.accum:.3e} "
                      f"himul={step_hi_mult/max(1,args.accum):.3f} "
                      f"hig={step_hi_gnorm:.3f} "
                      f"xf={step_x0f/args.accum:.5f} "
                      f"xfr={step_x0f_low/args.accum:.4f}/"
                      f"{step_x0f_mid/args.accum:.4f}/"
                      f"{step_x0f_high/args.accum:.4f} "
                      f"xfft={step_x0fft/args.accum:.5f}/{step_x0fft_n} "
                      f"xwpt={step_x0wpt/args.accum:.5f}/{step_x0wpt_n} "
                      f"xdtc={step_x0dtc/args.accum:.5f}/{step_x0dtc_n} "
                      f"vb={step_vbl/args.accum:.5f}/"
                      f"{step_vbm/args.accum:.5f}/"
                      f"{step_vbh/args.accum:.5f} "
                      f"bsreg={step_bsreg/args.accum:.6f} "
                      f"ltv={step_ltv/args.accum:.6f} lc={step_lc/args.accum:.5f} "
                      # σ 统计只在日志步取回 GPU→CPU（--log-every=20 时每20步3次）
                      f"sig={(float(step_t_sum)/max(1,step_t_n)):.3f}/"
                      f"{float(step_t_min):.3f}/{float(step_t_max):.3f} "
                      f"bcn={(0.0 if bcn_now is None else float(bcn_now)):.2e} "
                      f"bhr={bhr_str} "
                      f"dcg={(0.0 if dcg_now is None else float(dcg_now)):.4f} "
                      f"dcr={(0.0 if dcr_now is None else float(dcr_now)):.4f} "
                      f"pnrz={(0.0 if pnrz_now is None else float(pnrz_now)):.4f} "
                      f"chstd={step_chstd/args.accum:.5f} {watch.report(model)}", flush=True)
                if _stiv_on and _stiv_counts is not None:
                    _tsum = max(1, sum(_stiv_counts.values()))
                    print(f"[stiv-dist] step={step} cumulative="
                          + "/".join(f"{k}:{v}({100.0*v/_tsum:.1f}%)"
                                     for k, v in _stiv_counts.items()),
                          flush=True)
                # 2026-12-09 OOM 取证按证据修：native allocator 每步留 inactive_split
                # ~1.4-1.7GB，8 步后申请连续块失败。周期性 empty_cache() 把
                # reserved 里的空闲块主动还给驱动，避免碎片累积。0=回滚。
                _flush_every = int(getattr(args, "cache_flush_every", 4) or 0)
                if _flush_every > 0 and step % _flush_every == 0:
                    torch.cuda.empty_cache()
                # 2026-12-04 后段守卫：route 跳变硬拦截 + skip/route 自动降级
                _route_now = float(step_route) / max(1, args.accum)
                _rjump = float(os.environ.get("ROUTE_HALT_JUMP", "0") or 0)
                _rgrace = float(os.environ.get("ROUTE_HALT_WARMUP", "50") or 0)
                # 原始 route 在高σ批次间抖动可达数倍（0.08->0.29），直接按原值
                # 判 20% 会每 60 步误停机。改用 5 步 EMA 判同一阈值：保留停机
                # 语义，但只拦截持续性跳变，不过滤掉正常批次 noise 之外的信号。
                _rp = _GUARD["last_route"]
                _re = (_rp if _rp is None
                       else 0.8 * _rp + 0.2 * _route_now)
                if (_rjump > 0 and _rp is not None
                        and step - start_step >= _rgrace
                        and _rp > 1e-6
                        and abs(_re - _rp) / _rp > _rjump):
                    print(f"[ROUTE-JUMP] step={step} ema {_rp:.4f}->{_re:.4f} "
                          f"raw={_route_now:.4f} delta={abs(_re-_rp)/_rp:.1%} "
                          f"> {_rjump:.0%}", flush=True)
                    if _env_flag("NAN_HALT", True):
                        _nan_halt(step, "route_jump",
                                  f"ema {_rp:.4f}->{_re:.4f}", samplers)
                _GUARD["last_route"] = _re
                if os.environ.get("SKIP_STREAK_REMEDY") == "1":
                    if _GUARD["last_skip_step"] == step:
                        _GUARD["skip_streak"] += 1
                    else:
                        _GUARD["skip_streak"] = 0
                    if _GUARD["skip_streak"] >= 2:
                        _GUARD["lr_scale"] = max(0.5, _GUARD["lr_scale"] * 0.8)
                        _GUARD["trd_scale"] = max(0.4, _GUARD["trd_scale"] * 0.85)
                        _bsa_sched.max_sparsity = max(
                            0.5, _bsa_sched.max_sparsity * 0.9)
                        print(f"[REMEDY] step={step} skip_streak=2 "
                              f"lr_scale={_GUARD['lr_scale']:.3f} "
                              f"trd_scale={_GUARD['trd_scale']:.3f} "
                              f"bsa_max={_bsa_sched.max_sparsity:.3f}", flush=True)
                        _GUARD["skip_streak"] = 0
                if (os.environ.get("ROUTE_RISE_REMEDY") == "1"
                        and args.log_every and step % args.log_every == 0):
                    _hs = _GUARD["route_samples"]
                    _hs.append(_route_now)
                    if len(_hs) > 3:
                        _hs.pop(0)
                    if (_GUARD["route_stage_base"] is None
                            or _GUARD["route_stage_idx"] != step // 100):
                        _GUARD["route_stage_base"] = _route_now
                        _GUARD["route_stage_idx"] = step // 100
                    _rb = _GUARD["route_stage_base"]
                    _rise2 = bool(len(_hs) >= 3 and _hs[-1] > _hs[-2] > _hs[-3])
                    _rise10 = bool(_rb > 1e-6 and (_route_now - _rb) / _rb > 0.10)
                    if _rise2 or _rise10:
                        _GUARD["trd_scale"] = max(0.4, _GUARD["trd_scale"] * 0.85)
                        _bsa_sched.max_sparsity = max(
                            0.5, _bsa_sched.max_sparsity * 0.9)
                        print(f"[ROUTE-REMEDY] step={step} rise2={_rise2} "
                              f"rise10={_rise10} trd_scale={_GUARD['trd_scale']:.3f} "
                              f"bsa_max={_bsa_sched.max_sparsity:.3f}", flush=True)
                        _GUARD["route_stage_base"] = _route_now
                        _hs.clear()
                if os.environ.get("CLAMP_STAT") == "1":
                    _fh_c = getattr(model, "full_head", None)
                    _sat = getattr(_fh_c, "_last_clamp_sat", None)
                    if _sat is not None:
                        print(f"[clamp] step={step} hi={_sat[0]:.4f} lo={_sat[1]:.4f} "
                              f"wabs={getattr(_fh_c, '_last_w_absmean', 0.0):.4e}", flush=True)
                if prof_on:
                    print(f"[profile] step={step} shape={tuple(xt.shape)} "
                          f"data={prof['data']:.3f}s fwd={prof['fwd']:.3f}s "
                          f"aux={prof['aux']:.3f}s bwd={prof['bwd']:.3f}s "
                          f"clip={prof['clip']:.3f}s opt={prof['opt']:.3f}s "
                          f"total={time.time()-prof_step0:.3f}s", flush=True)

            # 2026-12-08 DPL 旁挂 Shadow：每步用本步 enc hidden（5691 快照）独立学一次。
            # _DPL_SHADOW.step 内部对输入 detach + fp32，绝不进主干 loss / 计算图。
            if _DPL_SHADOW is not None and _main_enc_feature is not None:
                try:
                    _dpl_out = _DPL_SHADOW.step(_main_enc_feature, step=step,
                                                cond=_main_cond_snapshot)
                    if _dpl_out and (args.log_every and step % args.log_every == 0):
                        print(f"[dpl-shadow] step={step} loss={_dpl_out['loss']:.5f} "
                              f"res={_dpl_out['l_res']:.5f} tmp={_dpl_out['l_tmp']:.5f} "
                              f"rel={_dpl_out['l_rel']:.5f} gn={_dpl_out['gnorm']:.3f} "
                              f"rho={_dpl_out.get('rho_s', 0):.3f}/"
                              f"{_dpl_out.get('rho_f', 0):.3f} "
                              f"ovar={_dpl_out.get('out_var', 0):.2e} "
                              f"rank={_dpl_out.get('eff_rank', 0)} "
                              f"act={int(_dpl_out.get('act', False))} "
                              f"var={_dpl_out.get('l_var', 0):.4f} "
                              f"cov={_dpl_out.get('l_cov', 0):.4f} "
                              f"orth={_dpl_out.get('l_orth', 0):.4f} "
                              f"warm={_dpl_out.get('coupling_warmup', 1):.2f} "
                              f"upd={_dpl_out['updates']}", flush=True)
                except Exception as _dpl_step_err:
                    print(f"[dpl-shadow][warn] step={step} shadow 更新失败（主线不受影响）: "
                          f"{_dpl_step_err}", flush=True)

            _sampled_here = False
            if args.save_every and step % args.save_every == 0:
                save_ckpt(model, step, step_loss, args.out, f"backbone_step{step}.pt")
                if args.prune:
                    prune_old(args)
                if (step in STAGE_ENDS or step in _parse_sample_steps(args.sample_at)) and not args.no_ckpt:
                    for _th in _save_threads:
                        _th.join()
                    sample_hook(spec, step, args)
                    _sampled_here = True
            # 终点不是 save_every 整数倍时补一份标准名，保证续训/停机点一定有档
            if (step == args.until_step and step not in STAGE_ENDS
                    and not (args.save_every and step % args.save_every == 0)):
                save_ckpt(model, step, step_loss, args.out, f"backbone_step{step}.pt")
                if (step in _parse_sample_steps(args.sample_at)) and not args.no_ckpt:
                    for _th in _save_threads:
                        _th.join()
                    sample_hook(spec, step, args)
                    _sampled_here = True
            if step in STAGE_ENDS:
                save_ckpt(model, step, step_loss, os.path.join(args.out, "stage_ckpts"),
                          f"backbone_step{step}_{spec.stage}.pt")
                # 2026-11-23 修复：阶段末（如 4000/7000）通常不是 save_every 的整数倍，
                # 若只写 stage_ckpts，final_master.latest_ckpt() 会看不到 step4000 →
                # 误判「无 4000 checkpoint」而中止 B1（整夜白跑）。故根部再存一份标准名。
                if not (args.save_every and step % args.save_every == 0):
                    save_ckpt(model, step, step_loss, args.out, f"backbone_step{step}.pt")
                if not _sampled_here and not args.no_ckpt:
                    for _th in _save_threads:
                        _th.join()
                    sample_hook(spec, step, args)

            # ================= 4000 步换装 =================
            # 用户要求：训练暂停 -> 释放 DiT 权重显存 -> 加载 M5B 教师 -> 遍历 DS2 批量生成
            # 教师缓存 -> 保存完毕 -> 释放教师显存 -> 重载 DiT -> 自动启动 P2 蒸馏。
            # 教师走独立子进程（tools/teacher_generator.py，本地直推理、不依赖 ComfyUI 服务）：
            # 子进程退出后 HIP 显存由驱动整块回收，比进程内 del+empty_cache 干净。
            if (step == SWAP_STEP and args.p2_autogen and not _did_swap
                    and args.until_step > SWAP_STEP):
                _did_swap = True
                print("=" * 78, flush=True)
                print(f"[swap] step {SWAP_STEP} 到点：暂停训练 → 释放 DiT → 本地直推理教师 → 重载 DiT", flush=True)
                for th in _save_threads:
                    th.join()
                _save_threads.clear()
                four_k = os.path.join(args.out, f"backbone_step{SWAP_STEP}.pt")
                if not os.path.isfile(four_k):
                    # 换装后必须能从 4000 步权重续上，落盘不能等后台线程
                    save_ckpt(model, SWAP_STEP, step_loss, args.out, f"backbone_step{SWAP_STEP}.pt")
                    for th in _save_threads:
                        th.join()
                    _save_threads.clear()

                del model, opt, opt_gate, watch, _buf
                model = opt = opt_gate = watch = _buf = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
                free, total = torch.cuda.mem_get_info()
                print(f"[swap] DiT 已释放 free={free/1e9:.2f}/{total/1e9:.2f}GB", flush=True)
                if free / 1e9 < args.p2_min_free:
                    raise SystemExit(
                        f"[fatal] 释放 DiT 后空闲仍只有 {free/1e9:.2f}GB < "
                        f"{args.p2_min_free:.1f}GB，拒绝加载教师（会挤爆显存）")

                here = os.path.dirname(os.path.abspath(__file__))
                gen = os.path.abspath(os.path.join(here, "..", "tools", "teacher_generator.py"))
                if not os.path.isfile(gen):
                    raise SystemExit(f"[fatal] 找不到教师生成器: {gen}")
                cmd = [sys.executable, gen,
                       "--latent-dir", os.path.abspath(os.path.join(here, args.p2_latent_dir)),
                       "--prompts", os.path.abspath(os.path.join(here, args.p2_prompts)),
                       "--out", os.path.abspath(os.path.join(here, args.p2_out)),
                       "--cfg", str(args.p2_cfg),
                       "--min-samples", str(args.p2_min),
                       "--min-free-gb", str(args.p2_min_free)]
                if args.p2_limit:
                    cmd += ["--limit", str(args.p2_limit)]
                print("[swap] 调用: " + " ".join(cmd), flush=True)
                t_sw = time.time()
                rc = subprocess.call(cmd, cwd=here)
                print(f"[swap] 教师子进程退出 rc={rc}，用时 {time.time()-t_sw:.0f}s", flush=True)
                if rc != 0:
                    raise SystemExit("[fatal] 教师缓存生成失败（rc!=0），拒绝在空/残缺缓存上启动 P2")

                data["ds2"] = list_pt(args.p2_out)
                if len(data["ds2"]) < args.p2_min:
                    raise SystemExit(f"[fatal] ds2 缓存 {len(data['ds2'])} 条 < {args.p2_min}，不启动 P2")
                print(f"[swap] ds2 缓存就绪 {len(data['ds2'])} 条", flush=True)

                free, _ = torch.cuda.mem_get_info()
                print(f"[swap] 教师已释放 free={free/1e9:.2f}GB（重载 DiT 需 ≥{MIN_FREE_GB_DIT:.1f}GB）", flush=True)
                if free / 1e9 < MIN_FREE_GB_DIT:
                    raise SystemExit(
                        f"[fatal] 教师释放后空闲只有 {free/1e9:.2f}GB < {MIN_FREE_GB_DIT:.1f}GB")

                model = build_model(args.model, args).to(device).to(dtype).train()
                ck = torch.load(four_k, map_location="cpu", weights_only=False)
                msd = model.state_dict()
                bad = [k for k, v in ck["model"].items()
                       if k in msd and tuple(v.shape) != tuple(msd[k].shape)]
                if bad:
                    raise SystemExit(f"[fatal] 重载 4000 步权重形状不符 {len(bad)} 项：{bad[:3]}")
                model.load_state_dict(ck["model"], strict=False)
                del ck
                gc.collect()
                torch.cuda.empty_cache()
                n_gate_fp32 = promote_gate_params_fp32(model)
                sr_master = _build_sr_master(model, args)
                _sr_src = sr_master.param_source if (sr_master is not None and sr_master.enabled) else None
                opt, opt_gate = make_optimizers(model, args, param_source=_sr_src)
                _SAVE_OPTIM.clear()
                _SAVE_OPTIM.update({"opt": opt, "opt_gate": opt_gate})
                opt_audit = audit_optimizer_coverage(
                    model, opt, opt_gate, param_source=_sr_src,
                    confirm_frozen_head_final=bool(getattr(
                        args, "confirm_frozen_head_final", False)))
                print(f"[opt-audit] {opt_audit}", flush=True)
                print(f"[swap][gate] 门控 fp32 化 {n_gate_fp32} 个", flush=True)
                watch = UpdateWatch(model)
                _buf = {"t_emb": None, "text_emb": None}
                _f5_done = False           # 新模型实例，4001 步重新冻结谱范数
                running, zero_running, n_done = 0.0, 0.0, 0
                best_loss = float("inf")
                torch.cuda.reset_peak_memory_stats()
                print(f"[swap] DiT 重载完成，自动接 P2 蒸馏（step {SWAP_STEP+1} 起）", flush=True)
                print("=" * 78, flush=True)

            if args.cycle_steps > 0 and step >= cycle_end:
                for th in _save_threads:
                    th.join()
                # 周期退出前强制存档：否则 save_every=25 时 cycle_end 不是 25 倍数，
                # 会丢掉最后不到 25 步，外层循环从旧 ckpt 续就倒退了。
                try:
                    save_ckpt(model, step, step_loss, args.out, f"backbone_step{step}.pt")
                    print(f"[cycle][save] 强制存档 backbone_step{step}.pt", flush=True)
                except Exception as _ce:
                    print(f"[cycle][warn] 强制存档失败 {_ce}，退出前已有存档仍可用", flush=True)
                print(f"[cycle] step {step} 周期结束，干净退出清 HIP 碎片", flush=True)
                sys.exit(CYCLE_EXIT)

    except torch.cuda.OutOfMemoryError as e:
        print(f"[OOM] step {step}: {str(e)[:180]}", flush=True)
        # 显存取证：先报告后 empty_cache（empty 后统计就没意义了）
        memory_report(f"OOM-step{step}")
        save_memory_snapshot(args.out, step)
        torch.cuda.empty_cache()
        # F2: OOM 前先落 emergency ckpt，避免 save-every=200 时白跑 17–46 分钟。
        # save_ckpt 内部已串行 join 写盘线程并写 CPU state + sidecar；失败不能覆盖原始 OOM。
        _emergency_model = locals().get("model", None)
        if _emergency_model is not None and not bool(_TRAIN_CONFIG.get("no_ckpt")):
            _emergency_loss = locals().get("step_loss", None)
            if _emergency_loss is None:
                _emergency_loss = locals().get("loss", float("nan"))
            try:
                _emergency_name = f"emergency_step{step}.pt"
                save_ckpt(_emergency_model, step, _emergency_loss,
                          args.out, _emergency_name)
                print(f"[OOM][ckpt] 已落盘 {_emergency_name}", flush=True)
            except Exception as _ce:
                print(f"[OOM][ckpt][warn] emergency ckpt 保存失败: "
                      f"{type(_ce).__name__}: {_ce}", flush=True)
        sys.exit(OOM_EXIT)

    for th in _save_threads:
        th.join()
    # Windows + ROCm 的 python.exe 在解释器退出阶段偶发把进程码改成 1，
    # 即使权重已原子落盘、[done] 已打印。给上层一个磁盘上的完成标记，
    # 并在所有写盘线程 join 后强制 0 退出，避免自动链路把成功节点误判成失败。
    try:
        with open(os.path.join(args.out, ".train_done"), "w", encoding="utf-8") as f:
            f.write(f"step={args.until_step}\nloss={float(loss.detach()):.8f}\n")
    except Exception as e:
        print(f"[done][warn] 写完成标记失败：{e}", flush=True)
    if _speed_stats["n"] > 0:
        print(f"[speed-summary] 稳定步={_speed_stats['n']} "
              f"avg={_speed_stats['sum']/_speed_stats['n']:.2f}s/step "
              f"max={_speed_stats['max']:.2f}s/step "
              f"alerts={_speed_stats['alerts']}", flush=True)
    # FA2 命中率：成功时完全静默，不主动打印就无法判断加速是真是假。
    try:
        from attn_backend import fa2_stats as _fa2_stats, attn_timing as _attn_tm
    except ImportError:
        try:
            from .attn_backend import fa2_stats as _fa2_stats, attn_timing as _attn_tm
        except ImportError:
            _fa2_stats = _attn_tm = None
    if _fa2_stats is not None and os.environ.get("PYRAGATE_TRITON_FA2", "0") == "1":
        _fa2_stats(verbose=True)
    if _attn_tm is not None and os.environ.get("PYRAGATE_ATTN_TIMING", "0") == "1":
        _tm = _attn_tm(verbose=True)
        _wall_ms = (time.time() - t_start) * 1000.0
        if _wall_ms > 0:
            print(f"[attn-timing] attention 占墙钟 {100.0*_tm['ms']/_wall_ms:.1f}% "
                  f"({_tm['ms']/1000:.1f}s / {_wall_ms/1000:.1f}s)", flush=True)
    print(f"[done] step {args.until_step} 完成，总耗时 {time.time()-t_start:.0f}s", flush=True)
    # 2026-12-02 硬规矩修复：每条数据最多两遍，短训（<save_every=50 样本）
    # 中途不落盘，退出若不 save 就会重复发同一批样本。正常退出前强制落盘所有账本。
    # 模块级 os._exit(0) 会绕过 atexit，必须显式调用。
    try:
        for _k, _sp in samplers.items():
            if hasattr(_sp, "save"):
                _sp.save()
        print(f"[data-budget] 退出落盘 {len(samplers)} 个账本: "
              + ", ".join(f"{k}(issued={getattr(sp, '_issued', '?')})"
                          for k, sp in samplers.items()), flush=True)
    except Exception as _ce:
        print(f"[done][fatal] 账本落盘失败（数据可能重复，禁止复用本次结果）: {_ce}", flush=True)
        raise
    # 模块级 os._exit(0) 会绕过 atexit；正常退出前显式 close，确保 rollup/探针缓冲落盘。
    try:
        if data_reporter is not None:
            data_reporter.close()
        if probe_log is not None:
            probe_log.close()
    except Exception as _ce:
        print(f"[done][warn] reporter/probe close: {_ce}", flush=True)


if __name__ == "__main__":
    main()
    # 明确覆盖 ROCm/Windows 解释器退出阶段的伪非零码；异常路径不会走到这里。
    os._exit(0)
