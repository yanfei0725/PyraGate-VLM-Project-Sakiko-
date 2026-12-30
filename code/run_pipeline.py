# -*- coding: utf-8 -*-
"""端到端出图管线驱动：采样子进程 -> 全量释放显存 -> 独立 FULL 解码子进程.

用法（本地 Windows 侧按 SSH 通道调用，或直接在远端 Linux 跑）：
  python run_pipeline.py --prompt-idx 0 --out-dir /path/to/run1 \
      [--ref-image ref.png] [--refgap-delta 0.5] [--tedio] [--decode-mode full] \
      [--make-video]

输出：
  out_dir/latent.pt, out_dir/sample_meta.json, out_dir/decode_meta.json,
  out_dir/decoded.npy, out_dir/frames/f000.png ..., (可选) out_dir/video.mp4
  out_dir/pipeline_report.json
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
# 子进程解释器：优先 PIPE_PY，否则沿用当前解释器（不再写死内部绝对路径）
PY = os.environ.get("PIPE_PY") or sys.executable


def _default_light_ckpt():
    """LiveLight 权重默认路径：PYRA_LIGHT_CKPT > 发布包 weights/ > 交给 unified_sample 默认."""
    env = os.environ.get("PYRA_LIGHT_CKPT")
    if env:
        return env
    cand = HERE.parent / "weights" / "livelight_analytic.pt"
    if cand.exists():
        return str(cand)
    return None



def run_cmd(cmd, label):
    print(f"[pipe] >>> {label}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    for line in p.stdout.strip().splitlines()[-30:]:
        print(f"[pipe]   {line}", flush=True)
    if p.returncode != 0:
        print(f"[pipe] !!! {label} FAILED (rc={p.returncode})", flush=True)
        print(p.stderr[-3000:], flush=True)
        raise RuntimeError(f"{label} failed")
    print(f"[pipe] <<< {label} done in {dt:.1f}s", flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--ref-image", default=None)
    ap.add_argument("--ref-frame", type=int, default=16)
    ap.add_argument("--pure-t2v", action="store_true", help="一键关闭全部叠加，逐位对齐冻结基线")
    ap.add_argument("--no-i2v", action="store_true")
    ap.add_argument("--no-refgap", action="store_true")
    ap.add_argument("--no-tedio", action="store_true")
    ap.add_argument("--refgap-delta", type=float, default=0.0)
    ap.add_argument("--refgap-alpha", type=float, default=0.0)
    ap.add_argument("--refgap-target", type=float, default=0.10)
    ap.add_argument("--refgap-fast", action="store_true")
    ap.add_argument("--refgap-chunk", type=int, default=256)
    ap.add_argument("--refgap-online", action="store_true", default=True)
    ap.add_argument("--gamma-edit", type=float, default=0.6)
    ap.add_argument("--gamma-keep", type=float, default=0.8)
    ap.add_argument("--online-region", default="all_edit", choices=["all_edit", "mass_split"])
    ap.add_argument("--online-scale", type=float, default=1.0)
    ap.add_argument("--tedio", action="store_true", default=False, help="显式 opt-in：Euler 模式启用 TeDiO（默认关闭，保持纯原生对照）")
    ap.add_argument("--mist-ia", type=float, default=0.0)
    ap.add_argument("--mist-st", type=float, default=0.0)
    ap.add_argument("--mist-scope", default="channel", choices=["channel", "global"])
    ap.add_argument("--light", default=None, help="LiveLight 3D 光照 x,y,z,intensity,r,g,b")
    ap.add_argument("--light-ckpt", default=_default_light_ckpt())
    ap.add_argument("--light-gate", type=float, default=1.0)
    ap.add_argument("--light-strength", type=float, default=1.0)
    ap.add_argument("--light-layers", default=None)
    ap.add_argument("--light-from-ref", action="store_true")
    ap.add_argument("--no-light", action="store_true")
    ap.add_argument("--sage-attn", action="store_true", default=True)
    ap.add_argument("--no-sage-attn", action="store_false", dest="sage_attn")
    ap.add_argument("--solver", default="rpu_x2", choices=["euler", "unipc", "flow_wls", "rpu_x2"],
                    help="默认 rpu_x2 = E4_fast（RPU-Solver-X2 自适应 2-6 阶 + 有理阻尼）")
    ap.add_argument("--update-rule", default=None, choices=["euler", "unipc2m", "flow_wls", "rpu_x2"],
                    help="显式 L1 更新规则（透传给子进程；与 --solver 冲突时子进程报错）")
    ap.add_argument("--sigma-grid", default="native", choices=["native", "karras"],
                    help="sigma 网格（karras 预留未实现，会被拒绝）")
    ap.add_argument("--unipc-order", type=int, default=2)
    ap.add_argument("--unipc-variant", default="bh1", choices=["bh1", "bh2"])
    ap.add_argument("--wls-degree", type=int, default=1)
    ap.add_argument("--wls-beta", type=float, default=0.0)
    ap.add_argument("--wls-exp-weight", action="store_true", help="Flow-WLS 启用 UniPC 对齐的 φ_k 指数积分权重")
    ap.add_argument("--rpu-order-max", type=int, default=6)
    ap.add_argument("--rpu-damping", action="store_true", default=True)
    ap.add_argument("--no-rpu-damping", action="store_false", dest="rpu_damping")
    ap.add_argument("--rpu-kappa", type=float, default=10.0)
    ap.add_argument("--rpu-mu", type=float, default=10.0)
    ap.add_argument("--rpu-adaptive", action="store_true", default=True)
    ap.add_argument("--no-rpu-adaptive", action="store_false", dest="rpu_adaptive")
    ap.add_argument("--rpu-tau", default="3.5,2.2,1.9,1.75")
    ap.add_argument("--rpu-cache", type=int, default=None)
    ap.add_argument("--rpu-no-fast", action="store_true")
    ap.add_argument("--flowmo-shrink", type=float, default=0.0)
    ap.add_argument("--flowmo-shrink-mode", default="laplacian", choices=["laplacian", "mean"])
    ap.add_argument("--flowmo-shrink-norm", default="max", choices=["max", "sqrt", "unit"])
    ap.add_argument("--flowmo-shrink-sigma", type=float, default=None)
    ap.add_argument("--self-refining", action="store_true")
    ap.add_argument("--sr-steps", type=int, default=3)
    ap.add_argument("--sr-k", type=int, default=2)
    ap.add_argument("--sr-tau", type=float, default=0.5)
    ap.add_argument("--sr-mask", default="element", choices=["element", "patch"])
    ap.add_argument("--sr-fixed-eps", action="store_true")
    ap.add_argument("--decode-mode", default="full", choices=["full", "tile30", "tile24", "tile16", "tile2x"])
    ap.add_argument("--clu-ckpt", default=None, help="CLU 确定性 latent 2x 超分权重")
    ap.add_argument("--make-video", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # 1) 采样子进程（完成后进程退出 -> 显存全量释放）
    sample_cmd = [PY, str(HERE / "unified_sample.py"),
                  "--prompt-idx", str(a.prompt_idx), "--seed", str(a.seed), "--steps", str(a.steps),
                  "--out", str(out / "latent.pt"), "--meta", str(out / "sample_meta.json")]
    if a.ref_image:
        sample_cmd += ["--ref-image", a.ref_image, "--ref-frame", str(a.ref_frame)]
    for flag in ("pure_t2v", "no_i2v", "no_refgap", "no_tedio", "refgap_fast", "no_light"):
        if getattr(a, flag):
            sample_cmd += ["--" + flag.replace("_", "-")]
    if a.refgap_delta != 0.0 or a.refgap_alpha != 0.0:
        sample_cmd += ["--refgap-delta", str(a.refgap_delta), "--refgap-alpha", str(a.refgap_alpha),
                       "--refgap-target", str(a.refgap_target)]
    if a.refgap_online:
        sample_cmd += ["--refgap-online", "--gamma-edit", str(a.gamma_edit),
                       "--gamma-keep", str(a.gamma_keep), "--online-region", a.online_region,
                       "--online-scale", str(a.online_scale), "--refgap-chunk", str(a.refgap_chunk)]
    if a.tedio:
        sample_cmd += ["--tedio"]
    if a.mist_ia != 0.0 or a.mist_st != 0.0:
        sample_cmd += ["--mist-ia", str(a.mist_ia), "--mist-st", str(a.mist_st),
                       "--mist-scope", a.mist_scope]
    if a.light is not None:
        sample_cmd += ["--light=" + a.light]  # 负数光照值须用等号形式，避免被 argparse 当选项
    if a.light_ckpt:
        sample_cmd += ["--light-ckpt", a.light_ckpt]
    if a.light_gate != 0.0:
        sample_cmd += ["--light-gate", str(a.light_gate)]
    if a.light_strength != 1.0:
        sample_cmd += ["--light-strength", str(a.light_strength)]
    if a.light_layers:
        sample_cmd += ["--light-layers", a.light_layers]
    if a.light_from_ref:
        sample_cmd += ["--light-from-ref"]
    if a.sage_attn:
        sample_cmd += ["--sage-attn"]
    else:
        sample_cmd += ["--no-sage-attn"]
    # 求解器：无论哪种都必须显式传给子进程（否则子进程沿用默认 rpu_x2，--solver euler 会静默失效）
    sample_cmd += ["--solver", a.solver, "--sigma-grid", a.sigma_grid]
    if a.update_rule is not None:
        sample_cmd += ["--update-rule", a.update_rule]
    if a.solver in ("unipc", "flow_wls"):
        sample_cmd += ["--unipc-order", str(a.unipc_order),
                       "--unipc-variant", a.unipc_variant,
                       "--wls-degree", str(a.wls_degree), "--wls-beta", str(a.wls_beta)]
        if a.wls_exp_weight:
            sample_cmd += ["--wls-exp-weight"]
    if a.solver == "rpu_x2":
        sample_cmd += ["--rpu-order-max", str(a.rpu_order_max),
                       "--rpu-kappa", str(a.rpu_kappa), "--rpu-mu", str(a.rpu_mu),
                       "--rpu-tau", a.rpu_tau, "--unipc-variant", a.unipc_variant]
        sample_cmd += ["--rpu-damping" if a.rpu_damping else "--no-rpu-damping"]
        sample_cmd += ["--rpu-adaptive" if a.rpu_adaptive else "--no-rpu-adaptive"]
        if a.rpu_cache is not None:
            sample_cmd += ["--rpu-cache", str(a.rpu_cache)]
        if a.rpu_no_fast:
            sample_cmd += ["--rpu-no-fast"]
    if a.flowmo_shrink > 0.0:
        sample_cmd += ["--flowmo-shrink", str(a.flowmo_shrink),
                       "--flowmo-shrink-mode", a.flowmo_shrink_mode,
                       "--flowmo-shrink-norm", a.flowmo_shrink_norm]
        if a.flowmo_shrink_sigma is not None:
            sample_cmd += ["--flowmo-shrink-sigma", str(a.flowmo_shrink_sigma)]
    if a.self_refining:
        sample_cmd += ["--self-refining", "--sr-steps", str(a.sr_steps),
                       "--sr-k", str(a.sr_k), "--sr-tau", str(a.sr_tau), "--sr-mask", a.sr_mask]
        if a.sr_fixed_eps:
            sample_cmd += ["--sr-fixed-eps"]
    run_cmd(sample_cmd, "sample")

    # 2) 独立解码子进程（仅加载 VAE，FULL 解码 12.58GB 安全）
    dec_cmd = [PY, str(HERE / "fast_vae_decode.py"),
               "--latent", str(out / "latent.pt"), "--out", str(out / "decoded.npy"),
               "--mode", a.decode_mode, "--json", str(out / "decode_meta.json")]
    if a.clu_ckpt:
        dec_cmd += ["--clu-ckpt", a.clu_ckpt]
    run_cmd(dec_cmd, "decode")

    # 3) 帧 PNG + 可选视频
    arr = np.load(out / "decoded.npy")
    frames_dir = out / "frames"; frames_dir.mkdir(exist_ok=True)
    for i in range(arr.shape[0]):
        Image.fromarray((np.clip(arr[i], 0, 1) * 255).astype(np.uint8)).save(frames_dir / f"f{i:03d}.png")
    # 3 帧速览画廊
    fr = [0, arr.shape[0] // 2, arr.shape[0] - 1]
    h, w, _ = arr[0].shape; bar = 28
    can = Image.new("RGB", (w * 3, h + bar), (15, 15, 15)); dr = ImageDraw.Draw(can)
    for c, fi in enumerate(fr):
        can.paste(Image.fromarray((np.clip(arr[fi], 0, 1) * 255).astype(np.uint8)), (c * w, bar))
        dr.text((c * w + 8, 8), f"p{a.prompt_idx} seed{a.seed} {a.decode_mode} | f{fi}", fill=(245, 245, 245))
    can.thumbnail((1400, 1400))
    can.save(out / "preview.jpg", quality=90)
    if a.make_video:
        vcmd = ["ffmpeg", "-y", "-framerate", "8", "-i", str(frames_dir / "f%03d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out / "video.mp4")]
        try:
            run_cmd(vcmd, "encode video")
        except Exception:
            print("[pipe] ffmpeg 不可用，跳过视频", flush=True)

    sm = json.loads((out / "sample_meta.json").read_text())
    dm = json.loads((out / "decode_meta.json").read_text())
    report = {"total_wall_s": round(time.time() - t_all, 2),
              "sample_s": sm["sample_s"], "sample_peak_GB": sm["peak_GB"],
              "decode_s": dm["time_s"], "decode_peak_GB": dm["peak_GB"],
              "decode_mode": a.decode_mode, "i2v": sm["i2v"], "refgap": sm["refgap"], "tedio": sm["tedio"],
              "mist": sm.get("mist"), "clu": dm.get("clu"), "livelight": sm.get("livelight"),
              "sage_attn": sm.get("sage_attn"), "solver": sm.get("solver"),
              "flowmo_shrink": sm.get("flowmo_shrink"),
              "self_refining": sm.get("self_refining"),
              "latent_std": sm["latent_std"], "decoded_mean": dm["mean"], "decoded_std": dm["std"],
              "frames": arr.shape[0], "resolution": [w, h]}
    (out / "pipeline_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("[pipe] REPORT", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
