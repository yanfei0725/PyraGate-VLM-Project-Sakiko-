# -*- coding: utf-8 -*-
"""CLU 自监督训练 (VAE 感知 + 确定性 latent 2x 超分).

数据: 从 OpenVid_extracted 抽单帧 -> resize 960x1408 -> VAE encode 得 HR latent [1,48,1,60,88];
      LR = 空间 avg_pool(HR) -> [1,48,1,30,44].
监督: latent MSE + VAE 解码像素 MSE (VAE 感知, 对齐 decoder 特性).
时序: 训练用 T=1 单帧 (显存可行); 因果注意力沿 T 维在 9 帧推理时生效, 结构已 CPU 验证严格因果.
轻量: ~0.185M 参数, AdamW, 默认 200 步, 约 1-2 分钟.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
KR = os.environ.get("PYRA_K_ROOT", "<K_ROOT>")
sys.path.insert(0, KR + "/ComfyUI-rocm/ComfyUI")
sys.path.insert(0, "<K_ROOT>/ai/_engines/_bridge/pyragate/tools/theseus_full_20261222_1658")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import comfy.sd, comfy.utils
from _infer_27layer_accept import HUMMING, DEV, DT
from clu_upscaler import CausalLatentUpscaler, clu_params

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--pix-w", type=float, default=0.1, help="VAE 解码像素损失权重")
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--n-videos", type=int, default=400)
ap.add_argument("--out", default="<CACHE_DIR>/clu_ckpt/clu_v1.pt")
a = ap.parse_args()

out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
EX_DIR = Path(KR + "/ai/datasets/OpenVid_extracted")
vids = sorted(EX_DIR.glob("*.mp4"))[:a.n_videos]
assert len(vids) > 0, f"no videos in {EX_DIR}"

# VAE
sd_v, md_v = comfy.utils.load_torch_file(HUMMING, return_metadata=True)
vae = comfy.sd.VAE(sd=sd_v, metadata=md_v)
vae.first_stage_model = vae.first_stage_model.to(DEV, dtype=DT).eval()
for p in vae.first_stage_model.parameters():
    p.requires_grad_(False)
del sd_v, md_v
torch.cuda.empty_cache()

model = CausalLatentUpscaler().to(DEV, DT)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
print(f"[clu] params={clu_params(model)} vae={len(vids)}videos steps={a.steps} lr={a.lr}", flush=True)

rng = np.random.default_rng(42)
def sample_pair():
    vp = vids[int(rng.integers(0, len(vids)))]
    cap = cv2.VideoCapture(str(vp))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(rng.integers(0, max(n, 1))))
    ok, fr = cap.read(); cap.release()
    if not ok or fr is None:
        return None
    # BGR uint8 -> RGB float [0,1] -> 960x1408
    img = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = cv2.resize(img, (1408, 960), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(img).to(DEV, DT).movedim(-1, 0).unsqueeze(0)  # [1,3,1,960,1408]
    with torch.no_grad():
        hr = vae.first_stage_model.encode(vae.process_input(x)).clone()  # [1,48,1,60,88]
    lr = F.avg_pool2d(hr.squeeze(2), kernel_size=2, stride=2).unsqueeze(2)  # [1,48,1,30,44]
    # 尺度对齐: 扩散 latent std≈0.79, 而真实视频 VAE encode 的 std 更小;
    # 把 (lr,hr) 按 lr 的全局 std 归一化到扩散 latent 尺度, 避免 CLU 学到"压方差"映射
    lr_std = lr.float().std().clamp_min(1e-4)
    scale = 0.79 / lr_std
    return lr * scale, hr * scale

t0 = time.time(); losses = []
# 小门控初值, 避免残差过大破坏 latent 方差
with torch.no_grad():
    model.res_gate.fill_(0.2)
    model.causal.gate.fill_(0.1)

for step in range(a.steps):
    pair = sample_pair()
    if pair is None:
        continue
    lr, hr = pair
    opt.zero_grad(set_to_none=True)
    pred = model(lr)  # [1,48,1,60,88]
    base = F.interpolate(lr.reshape(-1, 48, 30, 44), scale_factor=2,
                         mode="bilinear", align_corners=False).reshape(1, 1, 48, 60, 88).permute(0, 2, 1, 3, 4)
    # 高频残差监督: 学习 hr-base 的差值, 同时约束 pred 不偏离 base 方差
    lat_loss = F.mse_loss((pred - base).float(), (hr - base).float())
    var_loss = (pred.float().std() - base.float().std()).abs()
    loss = lat_loss + 0.5 * var_loss
    if a.pix_w > 0:
        with torch.no_grad():
            pix_gt = vae.process_output(vae.first_stage_model.decode(hr)).float()
        pix_pr = vae.process_output(vae.first_stage_model.decode(pred)).float()
        pix_loss = F.mse_loss(pix_pr, pix_gt)
        loss = loss + a.pix_w * pix_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(float(loss.detach()))
    if (step + 1) % 20 == 0 or step == 0:
        print(f"[clu] step {step+1}/{a.steps} loss={float(loss.detach()):.5f} lat={float(lat_loss.detach()):.5f} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)

ckpt = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "params": clu_params(model), "steps": a.steps, "lr": a.lr,
        "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
        "pix_w": a.pix_w, "note": "CLU self-supervised 2x latent upscaler (VAE-aware, causal)"}
torch.save(ckpt, out)
print("[clu] DONE", json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"}), flush=True)
