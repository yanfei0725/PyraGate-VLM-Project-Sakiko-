# -*- coding: utf-8 -*-
"""SNAO P1/P2/P3 端到端逐位验收：同 prompt/seed/steps/cfg，基线 vs 缓存版。

用法:
  python verify_snao_bitwise.py [--steps 2] [--out DIR]
输出: out/base_latent.pt, out/cache_latent.pt, out/VERIFY_SNAO.json
"""
import os, sys, json, time, argparse
from pathlib import Path
import torch

CODE = str(Path(__file__).resolve().parent)
sys.path.insert(0, CODE)
sys.path.insert(0, r"K:\ComfyUI-rocm\ComfyUI")

WDIR = r"K:\ai\2026-12-01-16-45-03\release_flash\weights"
VAE = r"K:\ai\cache\wan2.2_vae_official.safetensors"
TEXT_ENC = r"K:\ComfyUI-rocm\ComfyUI\models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors"
PROMPT = "A blue car driving through a neon-lit city street at night, cinematic, realistic."


def run_once(tag, out_dir, steps, seed, cache_on, slots, snao=None):
    # 每个分支独立子进程更干净，这里由外部调用两次；同进程需重建模型，故单次只跑一种配置。
    if snao is None:
        os.environ["PYRAGATE_SNAO_ROPE_CACHE"] = "1" if cache_on else "0"
        os.environ["PYRAGATE_SNAO_TEXT_CACHE"] = "1" if cache_on else "0"
        os.environ["PYRAGATE_CROSS_KV_SLOTS"] = str(slots if cache_on else 1)
    else:
        rope, text, kv = snao
        os.environ["PYRAGATE_SNAO_ROPE_CACHE"] = str(rope)
        os.environ["PYRAGATE_SNAO_TEXT_CACHE"] = str(text)
        os.environ["PYRAGATE_CROSS_KV_SLOTS"] = str(kv)
    os.environ["PYRAGATE_SAGE"] = "1"
    os.environ["PYRAGATE_ROPE_FAST"] = "1"
    os.environ["PYRAGATE_SEQ_CFG"] = "1"
    os.environ["PYRAGATE_NATIVE_FUSION"] = "1"

    import public_runtime as PR
    import snao_runtime_cache as SNAO

    t0 = time.time()
    eng = PR.build_engine(prompt_idx=0, prompt=PROMPT, weights_dir=WDIR,
                          vae_ckpt=VAE, text_enc=TEXT_ENC, cond_cache=None,
                          device="cuda", dtype=torch.bfloat16,
                          steps=steps, need_vae=False)
    load_s = round(time.time() - t0, 1)
    mp = eng["mp"]
    cond = eng["cond"]
    empty = eng["empty"]
    ks = eng["ks"]
    samp = eng["samp"]
    print(f"[{tag}] loaded {load_s}s ident={json.dumps(eng['ident'].get('snao'), ensure_ascii=False)}", flush=True)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 与全项目一致的 720P 口径：固定 noise / latent_image + euler/simple，12 步
    import comfy.samplers
    shape = (1, 48, 9, 30, 44)
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(shape, generator=g, dtype=torch.float32).to("cuda", torch.bfloat16)
    lat0 = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    t0s = time.time()
    with torch.no_grad():
        latent = comfy.samplers.sample(mp, noise, cond, empty, 6.0, "cuda",
                                       samp, eng["ks"].sigmas.to("cuda"), {},
                                       latent_image=lat0, disable_pbar=True, seed=seed)
    sample_s = round(time.time() - t0s, 2)
    torch.cuda.synchronize()
    fp = out_dir / f"{tag}_latent.pt"
    torch.save(latent.cpu(), fp)
    stats = SNAO.stats()
    print(f"[{tag}] done shape={tuple(latent.shape)} sample_s={sample_s} "
          f"peak_GiB={round(torch.cuda.max_memory_allocated()/2**30,3)} "
          f"stats={json.dumps(stats)}", flush=True)
    return fp, stats, load_s, sample_s, round(torch.cuda.max_memory_allocated()/2**30, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default=None)
    ap.add_argument("--snao", default=None,
                    help="rope,text,slots 三元组，如 1,1,2；显式覆盖按 tag 推导的默认开关")
    a = ap.parse_args()
    out = Path(a.out or (CODE / "snao_verify"))
    out.mkdir(parents=True, exist_ok=True)
    cache_on = a.tag == "cache"
    snao = tuple(int(x) for x in a.snao.split(",")) if a.snao else None
    fp, stats, load_s, sample_s, peak_gib = run_once(a.tag, out, a.steps, a.seed, cache_on, a.slots, snao)
    meta = {"tag": a.tag, "steps": a.steps, "seed": a.seed,
            "slots": a.slots if cache_on else 1, "load_s": load_s,
            "sample_s": sample_s, "peak_GiB": peak_gib,
            "stats": stats, "latent": str(fp)}
    (out / f"{a.tag}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
