"""P1c 采纳项落地: 独立进程的快速 VAE 解码器 (只加载 VAE, 不加载扩散模型).

背景: 冻结基线 4.5581B 扩散模型(9.31GB)与 FULL 解码峰值(12.58GB)同进程需 ~21.9GB > 20GB,
故采样与解码必须分进程. 本脚本作为独立解码进程, 仅加载 VAE (~0.5GB), FULL 解码 12.58GB 安全.

结论 (2026-12-27): 当前 tile16/o4 = 19.25s, PSNR vs FULL 仅 44.9 (小 tile overlap 混合本身是近似);
FULL / 全空间 tile = 5.59s (3.4x), PSNR vs FULL 66.4 (几乎逐位一致), 真图肉眼不可分辨 -> 提速且更真.

用法:
  python fast_vae_decode.py --latent BASE_latent.pt --out BASE_dec.npy --mode full
  --mode: full (整段, 最快最真, ~12.6GB) | tile30 (全空间 tile, 同 full) | tile24 (6.3GB 折中) | tile16 (旧口径, 3.6GB)
"""
import argparse, json, os, sys, time
from pathlib import Path
KR = os.environ.get("PYRA_K_ROOT", "<K_ROOT>")
sys.path.insert(0, KR + "/ComfyUI-rocm/ComfyUI")
sys.path.insert(0, KR + "/ai/_engines/_bridge/pyragate/tools/theseus_full_20261222_1658")
import numpy as np, torch, comfy.sd, comfy.utils
from _infer_27layer_accept import HUMMING, DEV, DT

MODES = {
    "full":   None,  # first_stage_model.decode 整段
    "tile30": dict(tile_t=9, tile_x=30, tile_y=44, overlap=(0, 4, 4)),  # 全空间 tile ≈ FULL
    "tile24": dict(tile_t=9, tile_x=24, tile_y=24, overlap=(0, 4, 4)),  # 6.28GB 折中
    "tile16": dict(tile_t=9, tile_x=16, tile_y=16, overlap=(0, 4, 4)),  # 旧口径 3.57GB
    "tile2x": dict(tile_t=9, tile_x=24, tile_y=24, overlap=(0, 4, 4)),  # CLU 2x latent 专用
}

def decode_with_vae(vae, lat, mode):
    kw = MODES[mode]
    torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        if kw is None:
            dec = vae.process_output(vae.first_stage_model.decode(lat))
        else:
            dec = vae.decode_tiled_3d(lat, **kw)
    torch.cuda.synchronize()
    return np.clip(dec.movedim(1, -1).float().cpu().numpy()[0], 0.0, 1.0), time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="full", choices=list(MODES))
    ap.add_argument("--clu-ckpt", default=None, help="CLU 确定性 latent 2x 超分权重 (启用则自动用 tile2x 解码)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    lat = torch.load(a.latent, map_location="cpu").to(DEV, DT)
    mode = a.mode
    clu_info = None
    if a.clu_ckpt:
        from clu_upscaler import CausalLatentUpscaler, clu_params
        ck = torch.load(a.clu_ckpt, map_location="cpu", weights_only=False)
        clu = CausalLatentUpscaler().to(DEV, DT).eval()
        clu.load_state_dict(ck["state_dict"], strict=True)
        for p in clu.parameters():
            p.requires_grad_(False)
        t_clu = time.time()
        with torch.inference_mode():
            lat = clu(lat)  # [1,48,9,30,44] -> [1,48,9,60,88]
        clu_info = {"ckpt": a.clu_ckpt, "params": clu_params(clu),
                    "out_shape": list(lat.shape), "time_s": round(time.time() - t_clu, 2),
                    "res_gate": round(float(clu.res_gate.detach()), 4),
                    "causal_gate": round(float(clu.causal.gate.detach()), 4)}
        print("[clu]", json.dumps(clu_info, ensure_ascii=False), flush=True)
        if mode == "full":
            mode = "tile2x"
        del clu
        torch.cuda.empty_cache()
    sd_v, md_v = comfy.utils.load_torch_file(HUMMING, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd_v, metadata=md_v)
    vae.first_stage_model = vae.first_stage_model.to(DEV, dtype=DT).eval()
    del sd_v, md_v
    torch.cuda.empty_cache()
    arr, dt, pk = decode_with_vae(vae, lat, mode)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr.astype(np.float16))
    rec = {"mode": mode, "latent": a.latent, "out": str(out),
           "shape": list(arr.shape), "time_s": round(dt, 2), "peak_GB": round(pk, 2),
           "mean": round(float(arr.mean()), 5), "std": round(float(arr.std()), 5),
           "clu": clu_info}
    print("[fastdec]", json.dumps(rec, ensure_ascii=False), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
