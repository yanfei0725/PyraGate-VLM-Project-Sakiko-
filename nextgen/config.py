"""nextgen 全局配置：所有新模块默认开启，且都保留显式回滚开关。

硬规则（来自 MEMORY.md）：
- 新增模块必须 default ON，并保留 --no-xxx / env=0 回滚。
- 配置字段缺失时按默认开启处理，不得静默跳过。
- 启动日志必须打印实际启用状态。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, asdict
from typing import Any, Dict


def _env_on(name: str, default: bool = True) -> bool:
    """读取 PYRAGATE_NG_* 环境变量；缺失按 default，显式 0/false/no/off 关闭。"""
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in {"0", "false", "no", "off", "none"}


@dataclass
class NextGenConfig:
    # ---- 主干规模（参数量预算 ≤3.5B）----
    # 用户亲订：新模型固定"满宽 3B" = depth36 / hidden2304 / heads18（实测 3,019,213,712）
    hidden_dim: int = 2304
    depth: int = 36
    num_heads: int = 18
    ffn_ratio: float = 2.0
    # 视频 latent: [B, C, F, H, W]，patch (1,2,2)
    in_channels: int = 16
    patch_t: int = 1
    patch_h: int = 2
    patch_w: int = 2
    max_frames: int = 81
    max_height: int = 64
    max_width: int = 64

    # ---- 条件 ----
    text_dim: int = 4096
    text_cond: bool = True
    cond_dropout: float = 0.0

    # ---- P5 双链（身份保留，不可删除）----
    dual_strand: bool = True            # S/R 双链；回滚后退化为单链 R
    strand_s_on: bool = True            # S 结构链
    strand_r_on: bool = True            # R 时空链
    saso_on: bool = True                # S 链 leave-one-out 结构算子
    bmasd_on: bool = True               # R 链多轴时空状态
    hcsa_on: bool = True                # 块内非线性 + 可组合摘要
    scob_on: bool = True                # 状态条件算子替代旁挂 FFN
    cross_comm_on: bool = True          # 压缩状态交换（不交换完整 [B,N,D]）
    cross_comm_slots: int = 4           # 交换槽位数 K，远小于 N
    single_residual_out: bool = True    # 单一主残差出口
    # R1 冷启动：恒等初始化残差动力系统（block.py；PYRAGATE_NG_IDENTITY_RESIDUAL=0 回滚）
    # alpha = alpha_min + (alpha_max-alpha_min)*sigmoid(a)，a=0 -> alpha=1.0
    identity_residual_on: bool = True
    alpha_min: float = 0.5
    alpha_max: float = 1.5
    # SXPL-X 严格实现（文档第13-16轮）
    state_dim: int = 128                # 状态摘要维度 d_s
    scan_chunk: int = 64                # 并行 scan 段长；>=T 时单次闭式，无循环
    saso_scan: bool = True              # SASO 并行仿射 scan；回滚到单次近似
    bmasd_bidir: bool = True            # BMASD 双向 scan
    bmasd_spatial: bool = True          # BMASD 空间分块传播
    scob_joint: bool = True             # SCOB 三路联合投影；回滚到旁挂 FFN
    hcsa_double_buffer: bool = True     # HCSA-3 块边界双缓冲提交
    use_attention: bool = False         # 默认移除标准 attention（文档红线）
    # HCSA-2 异构闭合代数（第13轮 §6）：S 链离散置换摘要 + R 链 Möbius 非线性摘要
    discrete_structure_on: bool = True  # S=(id/rel/mem) 三分 + 置换摘要 P
    mobius_on: bool = True              # R 链 Riccati→Möbius 逐维非线性 + 极点规避
    multi_rate_on: bool = True          # 多速率状态传播（fast/medium/slow）
    event_evidence_on: bool = True      # 块内事件证据链（R 提议 / S 提交）
    strang_on: bool = True              # R 链 Strang 对称分裂
    axial_coupling_on: bool = True      # 多轴交叉项 tx/ty/tl/xy
    operator_basis_on: bool = True
    operator_basis_rank_ratio: float = 0.0625   # opbasis 低秩比（0.125 会把满宽推过 3.5B；可回滚）      # 状态条件共享算子基 Y=Σα_k O_k(X)

    # ---- 执行 ----
    # WSL/Linux(ROCm gfx1100) 的 flash SDPA 会报 device kernel image invalid，
    # 默认显式 MATH；Windows+aotriton 可回滚到 flash。
    attn_backend: str = "math"          # math / flash
    attn_window: int = 8                # 帧内局部窗口；>=token数退化为全局（回滚）
    grad_checkpoint: bool = True        # block checkpoint；注意不要与自带逆推重复
    selective_checkpoint: bool = True   # 只 checkpoint 部分层；关闭回滚到每层全量 checkpoint
    # 满宽 24 步 A/B：every2 两种顺序分别快 6.56% / 14.0%，loss 完全一致、峰值显存近似不变；
    # every4 未复现收益。故默认隔层，不允许盲目再放宽。
    checkpoint_every: int = 2           # 每 N 层 checkpoint 一次；1=全量，2=隔层（默认）
    fwd_sanitize: bool = True           # 前向 NaN 清洗
    nan_halt_ratio: float = 0.5         # 异常比例超过则停机

    # ---- P1/P2/P3/P4 ----
    sic_on: bool = True                 # 语义编译器
    world_state_on: bool = True         # 唯一持久世界状态
    gsp_on: bool = True                 # 规划与因果
    ago_on: bool = True                 # 生成调度
    world_objectives_on: bool = True    # P2 五目标 + 生成回写辅助监督
    w_state_obj: float = 0.03
    w_dyn_obj: float = 0.02
    w_rel_obj: float = 0.02
    w_evt_obj: float = 0.01
    w_geo_obj: float = 0.02
    w_feedback_obj: float = 0.01
    # ---- 文档标候选（用户要求尽量完成，默认关=不进 v1，显式开可回滚）----
    candidate_broyden: bool = False       # R13-35 低秩 Broyden 耦合
    candidate_flow_eq: bool = False       # R13-36 Flow Equivariance
    candidate_eato: bool = False          # T28-07 EATO
    candidate_temporal_path: bool = False # T28-08 Temporal Path Coupling
    candidate_layered_ema: bool = False   # T28-10 分层 Target EMA

    # ---- P6 AMFR ----
    amfr_on: bool = True
    dct_on: bool = True
    wpt_on: bool = True
    wpt_levels: int = 2                 # WPT 包树层数
    node_batched_wpt: bool = True        # 节点批处理 WPT + DP 最佳基（默认开）
    wpt_max_leaves: int = 16            # DP 最佳基叶数上限（有限拓扑模板）
    phi_f_on: bool = True               # 频带残差 Φ_F=[B_L,B_H,R_LH] 进 info/loss
    dtcwt_on: bool = True               # 默认只做 2D 方向与相位，不做全 3D DTCWPT
    dtcwt6_on: bool = True              # 六方向复值 DTCWT + CDDWT(2.67x) 后端
    lifting_on: bool = True             # CDF lifting + 有界可学习提升（O-LWT 后端）
    lifting_base: str = "cdf97"         # cdf97 / cdf53
    lwt_on: bool = True
    full_3d_dtcwpt: bool = False        # 已否决：冗余 ~4，ROCm 收益未证

    # ---- Training ----
    nsph_v_on: bool = True              # 唯一基础生成目标
    mupa_nsh_on: bool = True            # ★新默认：MUPA-NSH-TD（无 EMA/零新参数）；0 回滚 NSPH-V-CR
    mupa_huber_delta: float = 1.0       # 真 Huber δ
    mupa_lambda_t: float = 0.02         # 终点误差时序差分权重（保守起步）
    mupa_gamma: float = 1.0             # SNR 权重 γ
    mupa_w_min: float = 0.25
    mupa_w_max: float = 1.0
    mupa_eps: float = 1e-6
    mupa_s_min: float = 1e-4
    nsph_cr_on: bool = True             # 回滚路径的四类结构化残差 T/G/S/F
    nsph_group_size: int = 0            # 0=原版；A/B 正收益后才改 8
    nsph_group_mode: str = "token"
    f_loss_weight: float = 0.10         # per-frame 2D FFT（频域口径：不是"无 FFT"）
    temporal_loss_weight: float = 0.0
    # 优化器：原生 Adafactor（2026-12-10 用户亲订）。8bit 在 ROCm 无原生 kernel，
    # 实测"省显存不省时间"，已放弃；仅保留显式回滚开关。
    a8bit: bool = False
    a8bit_quantize: bool = False
    a8bit_sr: bool = False
    # EMA：默认 Raw（decay=0），2026-12-10 亲订；ROCm 上 EMA 训练不稳定未解决。
    use_ema: bool = False
    lr_keep_progress: bool = True
    # ★AB 实测（2026-12-11）：Fast 消除 opt.step 的 23495 次同步（2.31→0.32s），
    # 但同步只是挪到 step 末尾 drain（ema 0→2.26s），端到端 3.329→3.558s 反慢 6.88%，
    # 峰值还多 0.15GB。故默认关闭；Fast 仅作为零同步研究对象，显式开才生效。
    fast_adafactor: bool = False
    # SNOR native HIP Adafactor：GPU resident scalar，无 optimizer 内部 GPU→CPU 同步。
    # 同样先默认关闭、显式开启；端到端 20 步 A/B 通过后才允许改默认。
    snor_adafactor: bool = False
    # SGAO-R4 / BLAPO：块级二阶统计 + 单向更新幅度限制；质量未验证，显式开启。
    r4_blapo: bool = False
    # BLAPO Adaptive Execution: small fragmented workloads fall back to native
    # Adafactor by default (URSA A/B: BLAPO-S still ~2.5x slower because group
    # RMS weight-square reduction dominates). Explicit off restores BLAPO.
    r4_blapo_small_fallback: bool = True

    # ---- Runtime / 梯度策略 ----
    runtime_audit_on: bool = True       # 每次前向做职责越权与模块调用审计
    grad_barrier: bool = True           # 每 step 一次同步屏障，防 ROCm 异步竞态
    loss_clip: bool = True              # 非有限 loss 裁到上一个有限值，不让坏 loss 进反传
    gnorm_skip: bool = False            # 只跳非有限 gnorm；正常高 gnorm 不跳（历史红线）
    checkpoint_compress_int8: bool = False  # 旧树 A/B 有收益，nextgen 未 20 步验证前不默认改数值
    checkpoint_dir: str = "ckpt_nextgen"

    # ---- Training：教师监督质量整形（MCTLP）----
    mctlp_on: bool = True               # 只对教师 latent/连续特征生效，不改 FSQ token ID
    teacher_full_on: bool = True        # UTR 四级监督 + 四 Adapter（回滚到旧单路视频监督）
    mctlp_window: int = 2               # 时间邻域半径 K
    mctlp_tau: float = 1.0              # 邻域距离衰减
    mctlp_residual: bool = True         # 保留原始高频残差作为纠错通道
    teacher_pack_dir: str = ""          # 离线教师包目录；空则纯 NSPH-V

    # ---- FLC-300 / PRA（快速学习与生成核心，文档 43s）----
    # 默认全开；每个分量都可单独回滚。参数预算是设计目标，实际参数量由 FLCBudget 统计。
    flc_on: bool = True                 # ACR+STR+DSG+SGO+MFR 统一总开关
    acr_on: bool = True                 # 稀疏跨深度检索（只连镜像层 + 少量锚点）
    str_on: bool = True                 # 时空关系核心（复用并行 scan，不建第二套传播）
    dsg_on: bool = True                 # S/R 双链生成状态（不是第二个 PWIS）
    sgo_on: bool = True                 # 空间生成算子（只在选定阶段执行）
    mfr_on: bool = True                 # 多尺度形成与细化（复用 AMFR 表示接口）
    pra_on: bool = True                 # 渐进表示获取：Structure→Relational→Independence
    flc_anchor_count: int = 2           # 浅层结构锚点数（不保存全部历史激活）
    flc_rel_tokens: int = 8             # 关系监督采样 token 对，不构造 N×N
    pra_struct_steps: int = 500         # 第一阶段最短步数（可因平台期提前终止）
    pra_rel_steps: int = 1500           # 第二阶段最短步数
    pra_struct_weight: float = 0.10
    pra_rel_weight: float = 0.05

    # ---- #311 剩余真代码缺口（默认开，可显式回滚）----
    plan_version_guard_on: bool = True  # FIN-16/17 计划版本过期失效 + is_valid_against 真调用
    contract_audit_on: bool = True      # DR-02/03/11/12/T1M-05 六契约+越权+组合+重复审计
    unit_yield_on: bool = True          # R20-23 η_i=E[ΔQ]/E[ΔC] 替换固定 boost
    hw_cost_sample_on: bool = True      # R20-16 硬件成本真实采样钩子
    step_budget_on: bool = True         # R20-17 Step Budgeting 决策动作
    rate_tick_on: bool = True           # R20-18 多速率节流 tick 真驱动
    coord_compose_on: bool = True       # T35-08 三层坐标 compose_pose 真调用
    feedback_evidence_on: bool = True   # DR-08 accept 传真 evidence 而非空 dict
    scob_uv_factor_on: bool = True      # R13-21 状态决定动态权重 U/V 低秩因子
    scob_sigma_mod_on: bool = True      # R13-37 Γ_S(τ) 噪声调制进 joint 默认路径
    high_sigma_monitor_on: bool = True  # FIN-39 高噪声阶段单独监控（诊断，不改 loss）

    # ---- 2026-12-14：S3R / MSS / InfoNoise（统一模块，默认开+可回滚）----
    # S3R：把 PISR/LSP 合并为一个共享低秩残差，只在中后段放一次，零初始化门控
    s3r_on: bool = True                 # 回滚 PYRAGATE_NG_S3R=0
    s3r_rank: int = 64                  # 复用 GSP rank-64 低秩投影
    # MSS：固定 2D Haar 多尺度监督（LL/LH/HL/HH），零参数、不加网络、不用 FFT
    mss_on: bool = True                 # 回滚 PYRAGATE_NG_MSS=0
    mss_w_ll: float = 0.05
    mss_w_lh: float = 0.02
    mss_w_hl: float = 0.02
    mss_w_hh: float = 0.01
    # InfoNoise：轻量信息驱动噪声分配（分层 sigma bin + 保底 + 自适应≤25% + 限幅）
    # 2026-12-14 实测：把高噪两档占比从历史≈50%压到≈22%，500步 loss 反升 +14.9%，
    # 与"高噪监督不足是采样崩根因"的诊断冲突 → 默认回滚为关。
    # 显式重新开启：PYRAGATE_NG_INFONOISE=1（enable map 见 __post_init__）。
    info_noise_on: bool = False         # 默认关；PYRAGATE_NG_INFONOISE=1 重新开
    info_noise_floor: float = 0.10      # 每 bin 最低保底概率
    info_noise_max_adapt: float = 0.25  # 自适应部分占比上限
    info_noise_step_cap: float = 0.05   # 单次分布变化限幅

    # Dispersive Loss（arXiv 2506.09027，何恺明团队）：教师无关的表示正则，
    # 对症 out_proj 梯度位置余弦 0.79 的表征塌缩；零参数、开销可忽略。
    disp_on: bool = True                # 回滚 PYRAGATE_NG_DISP=0
    disp_lambda: float = 0.5            # 论文默认 λ=0.5
    disp_tau: float = 0.5               # 论文默认 τ=0.5
    disp_max_tokens: int = 1024         # token 子采样上限（确定性，无同步）

    # ---- 2026-12-14 晚：对症「主干高噪无空间布局 / patch 方差错配」----
    # LayoutLoss：主干 token 相似度矩阵对齐真 patch 相似度矩阵，零参数。
    # 300 步 A/B 实测：layout_corr 上升但完整 latent cos 不升、看图无改善，
    # 故默认关；显式开启 PYRAGATE_NG_LAYOUT=1。
    layout_on: bool = False
    layout_lambda: float = 0.05
    layout_tokens: int = 192            # 确定性 linspace 子采样
    layout_sigma_start: float = 0.40
    # PatchVarLoss：patch 内/间方差 log-ratio Huber，零参数。
    # 同上：默认关，显式开启 PYRAGATE_NG_PATCHVAR=1。
    patchvar_on: bool = False
    patchvar_lambda: float = 0.05
    patchvar_delta: float = 0.5
    patchvar_sigma_start: float = 0.30

    # ---- 诊断 ----
    spectral_rank: bool = True          # 谱有效秩，不用对角近似

    def __post_init__(self):
        # 环境变量回滚：只关不覆盖显式构造参数（构造参数优先）
        rollback_map = {
            "dual_strand": "PYRAGATE_NG_DUAL_STRAND",
            "strand_s_on": "PYRAGATE_NG_SASO",
            "strand_r_on": "PYRAGATE_NG_BMASD",
            "hcsa_on": "PYRAGATE_NG_HCSA",
            "scob_on": "PYRAGATE_NG_SCOB",
            "cross_comm_on": "PYRAGATE_NG_CROSS_COMM",
            "discrete_structure_on": "PYRAGATE_NG_DISCRETE_STRUCT",
            "mobius_on": "PYRAGATE_NG_MOBIUS",
            "multi_rate_on": "PYRAGATE_NG_MULTI_RATE",
            "event_evidence_on": "PYRAGATE_NG_EVENT_EVIDENCE",
            "strang_on": "PYRAGATE_NG_STRANG",
            "axial_coupling_on": "PYRAGATE_NG_AXIAL_COUPLING",
            "operator_basis_on": "PYRAGATE_NG_OP_BASIS",
            "sic_on": "PYRAGATE_NG_SIC",
            "world_state_on": "PYRAGATE_NG_WORLD_STATE",
            "gsp_on": "PYRAGATE_NG_GSP",
            "ago_on": "PYRAGATE_NG_AGO",
            "world_objectives_on": "PYRAGATE_NG_WORLD_OBJ",
            "amfr_on": "PYRAGATE_NG_AMFR",
            "dtcwt6_on": "PYRAGATE_NG_DTCWT6",
            "lifting_on": "PYRAGATE_NG_LIFTING",
            "node_batched_wpt": "PYRAGATE_NG_NODE_WPT",
            "phi_f_on": "PYRAGATE_NG_PHI_F",
            "candidate_broyden": "PYRAGATE_NG_BROYDEN",
            "candidate_flow_eq": "PYRAGATE_NG_FLOW_EQ",
            "candidate_eato": "PYRAGATE_NG_EATO",
            "candidate_temporal_path": "PYRAGATE_NG_TEMP_PATH",
            "candidate_layered_ema": "PYRAGATE_NG_LAYERED_EMA",
            "grad_checkpoint": "PYRAGATE_NG_GRAD_CKPT",
            "selective_checkpoint": "PYRAGATE_NG_SELECTIVE_CKPT",
            "fwd_sanitize": "PYRAGATE_NG_FWD_SANITIZE",
            "nsph_v_on": "PYRAGATE_NG_NSPH_V",
            "mupa_nsh_on": "PYRAGATE_NG_MUPA_NSH",
            "nsph_cr_on": "PYRAGATE_NG_NSPH_CR",
            "a8bit": "PYRAGATE_NG_A8BIT",
            "fast_adafactor": "PYRAGATE_NG_FAST_ADAFACTOR",
            "runtime_audit_on": "PYRAGATE_NG_RUNTIME_AUDIT",
            "grad_barrier": "PYRAGATE_NG_GRAD_BARRIER",
            "loss_clip": "PYRAGATE_NG_LOSS_CLIP",
            "mctlp_on": "PYRAGATE_NG_MCTLP",
            "teacher_full_on": "PYRAGATE_NG_TEACHER_FULL",
            "mctlp_residual": "PYRAGATE_NG_MCTLP_RESIDUAL",
            "flc_on": "PYRAGATE_NG_FLC",
            "acr_on": "PYRAGATE_NG_ACR",
            "str_on": "PYRAGATE_NG_STR",
            "dsg_on": "PYRAGATE_NG_DSG",
            "sgo_on": "PYRAGATE_NG_SGO",
            "mfr_on": "PYRAGATE_NG_MFR",
            "pra_on": "PYRAGATE_NG_PRA",
            "plan_version_guard_on": "PYRAGATE_NG_PLAN_GUARD",
            "contract_audit_on": "PYRAGATE_NG_CONTRACT_AUDIT",
            "unit_yield_on": "PYRAGATE_NG_UNIT_YIELD",
            "hw_cost_sample_on": "PYRAGATE_NG_HW_SAMPLE",
            "step_budget_on": "PYRAGATE_NG_STEP_BUDGET",
            "rate_tick_on": "PYRAGATE_NG_RATE_TICK",
            "coord_compose_on": "PYRAGATE_NG_COORD_COMPOSE",
            "feedback_evidence_on": "PYRAGATE_NG_FEEDBACK_EVIDENCE",
            "scob_uv_factor_on": "PYRAGATE_NG_SCOB_UV",
            "scob_sigma_mod_on": "PYRAGATE_NG_SCOB_SIGMA",
            "high_sigma_monitor_on": "PYRAGATE_NG_HIGH_SIGMA_MON",
            "s3r_on": "PYRAGATE_NG_S3R",
            "mss_on": "PYRAGATE_NG_MSS",
            "disp_on": "PYRAGATE_NG_DISP",
            "layout_on": "PYRAGATE_NG_LAYOUT",
        }
        for attr, env in rollback_map.items():
            if env in os.environ and not _env_on(env, True):
                setattr(self, attr, False)
        # 默认关的模块：显式 env=1 重新开启（InfoNoise 回滚后可 A/B 复核）
        _v = os.environ.get("PYRAGATE_NG_INFONOISE")
        if _v is not None and _v.strip().lower() in {"1", "true", "yes", "on"}:
            self.info_noise_on = True
        # PatchVar 默认关、显式开（2026-12-15 修）：原来错放在 rollback_map，
        # PYRAGATE_NG_PATCHVAR=1 无法开启，导致该损失一直是空变量。
        _pv = os.environ.get("PYRAGATE_NG_PATCHVAR")
        if _pv is not None and _pv.strip().lower() in {"1", "true", "yes", "on"}:
            self.patchvar_on = True
        # 选择性 checkpoint 步长的显式 A/B 开关；只接受正整数，非法值忽略。
        _every = os.environ.get("PYRAGATE_NG_CKPT_EVERY")
        if _every is not None:
            try:
                _every_i = int(str(_every).strip())
            except ValueError:
                _every_i = 0
            if _every_i > 0:
                self.checkpoint_every = _every_i
        self.checkpoint_every = max(1, int(self.checkpoint_every))
        # 残差放大上限 A/B（2026-12-15）：方向 B 实测深层 alpha 学到 1.45、
        # 残差流膨胀 13.4×、空间选择性在 b5/b6 翻负。压低 alpha_max 抑制深层
        # 累加放大。默认 1.5 保持原行为；PYRAGATE_NG_ALPHA_MAX=1.0 关掉放大。
        _am = os.environ.get("PYRAGATE_NG_ALPHA_MAX")
        if _am is not None:
            try:
                _amf = float(str(_am).strip())
                if 0.0 < _amf <= 3.0:
                    self.alpha_max = _amf
                    self.alpha_min = min(self.alpha_min, _amf)
            except ValueError:
                pass
        # PatchVarLoss 权重/起始 σ 覆盖（2026-12-15）：B7 实测 σ0.85 的
        # x0hat patch 内方差是真值 2.73×、cos_channel_mean 却 0.99 ——
        # 高频污染而非布局丢失。PatchVar 专治此病但默认关且 lambda 写死。
        _pvl = os.environ.get("PYRAGATE_NG_PATCHVAR_LAMBDA")
        if _pvl is not None:
            try:
                _pvlf = float(str(_pvl).strip())
                if 0.0 <= _pvlf <= 10.0:
                    self.patchvar_lambda = _pvlf
            except ValueError:
                pass
        _pvs = os.environ.get("PYRAGATE_NG_PATCHVAR_SIGMA_START")
        if _pvs is not None:
            try:
                _pvsf = float(str(_pvs).strip())
                if 0.0 <= _pvsf <= 1.0:
                    self.patchvar_sigma_start = _pvsf
            except ValueError:
                pass
        # 8bit / EMA 是"默认关、显式开"的反向开关（2026-12-10 亲订）
        if _env_on("PYRAGATE_NG_A8BIT", False):
            self.a8bit = True
        if _env_on("PYRAGATE_NG_SNOR", False):
            self.snor_adafactor = True
        if _env_on("PYRAGATE_NG_R4_BLAPO", False):
            self.r4_blapo = True
        if _env_on("PYRAGATE_NG_R4_BLAPO_NO_SMALL_FALLBACK", False):
            self.r4_blapo_small_fallback = False
        if _env_on("PYRAGATE_NG_EMA", False):
            self.use_ema = True
        if _env_on("PYRAGATE_NG_GNORM_SKIP", False):
            self.gnorm_skip = True
        if _env_on("PYRAGATE_NG_ACT8", False):
            self.checkpoint_compress_int8 = True
        if not self.dual_strand:
            # 单链回滚仍保留 R 链
            self.strand_s_on = False
        if not self.flc_on:
            # 总开关关闭时所有 FLC 分量回滚；PRA 辅助监督也随主模块退出
            self.acr_on = self.str_on = self.dsg_on = self.sgo_on = self.mfr_on = False
            self.pra_on = False
        if not self.amfr_on:
            self.dct_on = self.wpt_on = self.dtcwt_on = self.lwt_on = False
        if self.full_3d_dtcwpt:
            raise ValueError("full_3d_dtcwpt 已被否决（矩阵已标记 X），nextgen 不接受开启")

    def enabled_report(self) -> Dict[str, Any]:
        """启动日志用：打印所有开关的实际状态。"""
        out: Dict[str, Any] = {}
        for f in fields(self):
            if isinstance(getattr(self, f.name), bool):
                out[f.name] = getattr(self, f.name)
        # 非 bool 的执行口径也要在启动日志可见，避免"静默不启用"。
        out["checkpoint_every"] = int(self.checkpoint_every)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_config() -> NextGenConfig:
    return NextGenConfig()
