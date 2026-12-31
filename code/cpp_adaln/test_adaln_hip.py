# -*- coding: utf-8 -*-
"""HIP AdaLN kernel 数值对拍与 microbench。"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaln_hip as AH

D = torch.device("cuda", 0)
DT = torch.bfloat16
torch.manual_seed(0)


def diff(a, b):
    d = (a.float() - b.float()).abs()
    return round(d.max().item(), 6), round((a.float() - b.float()).pow(2).mean().sqrt().item(), 6), \
           round(float(torch.equal(a, b)), 3)


B, L, C = 2, 2970, 3072
x = torch.randn(B, L, C, device=D, dtype=DT)
sh = torch.randn(B, 1, C, device=D, dtype=DT) * 0.1
sc = torch.randn(B, 1, C, device=D, dtype=DT) * 0.05
ln = torch.nn.LayerNorm(C, eps=1e-6, device=D, dtype=DT)
with torch.no_grad():
    ln.weight.copy_(torch.randn(C, device=D, dtype=DT) * 0.3 + 1.0)
    ln.bias.zero_()
norm = ln(x)
ref = torch.addcmul(sh, norm, 1.0 + sc)
out = AH.norm_mod(x, ln.weight, sh.squeeze(1), sc.squeeze(1), eps=1e-6)
print("[NORM_MOD no-uam]", diff(ref, out), flush=True)

dg = torch.randn(B, C, device=D, dtype=torch.float32) * 1e-4
db = torch.randn(B, C, device=D, dtype=torch.float32) * 1e-4
he = ref[..., 0::2].float(); ho = ref[..., 1::2].float()
th = torch.randn(B, C // 2, device=D, dtype=torch.float32) * 0.05
cs = torch.cos(th); sn = torch.sin(th)
de = dg[..., 0::2].unsqueeze(1); do = dg[..., 1::2].unsqueeze(1)
dbe = db[..., 0::2].unsqueeze(1); dbo = db[..., 1::2].unsqueeze(1)
ce = cs.unsqueeze(1); se = sn.unsqueeze(1)
ze = (1.0 + de) * (ce * he - se * ho) + dbe
zo = (1.0 + do) * (se * he + ce * ho) + dbo
ref_rot = torch.stack((ze, zo), dim=-1).flatten(-2).to(DT)
out_rot = AH.norm_mod(x, ln.weight, sh.squeeze(1), sc.squeeze(1), eps=1e-6,
                      dg=dg, db=db, cos=cs, sin=sn)
print("[NORM_MOD uam+rot]", diff(ref_rot, out_rot), flush=True)

y = torch.randn(B, L, C, device=D, dtype=DT)
gate = torch.randn(B, 1, C, device=D, dtype=DT) * 0.1
ref_g = torch.addcmul(x, y, gate)
out_g = AH.res_gate(x, y, gate.squeeze(1))
print("[RES_GATE]", diff(ref_g, out_g), "bad", int((ref_g.float() != out_g.float()).sum().item()), flush=True)

mod = torch.randn(6, C, device=D, dtype=DT)
e0 = torch.randn(B, 1, 6, C, device=D, dtype=DT)
delta = torch.randn(B, 6, C, device=D, dtype=torch.float32) * 1e-3
ref_e = (mod.to(torch.float32) + e0.squeeze(1).float() + delta).to(DT)
out_e = AH.e_merge(mod, e0, delta)
print("[E_MERGE]", diff(ref_e, out_e), flush=True)

# microbench
for name, fn in [
    ("hip norm_mod", lambda: AH.norm_mod(x, ln.weight, sh.squeeze(1), sc.squeeze(1))),
    ("torch norm+mod", lambda: torch.addcmul(sh, ln(x), 1.0 + sc)),
    ("hip res_gate", lambda: AH.res_gate(x, y, gate.squeeze(1))),
    ("torch addcmul", lambda: torch.addcmul(x, y, 1.0 + gate)),
]:
    for _ in range(3): fn()
    torch.cuda.synchronize()
    e0_ = torch.cuda.Event(True); e1_ = torch.cuda.Event(True); e0_.record()
    for _ in range(30): fn()
    e1_.record(); e1_.synchronize()
    print(f"[BENCH] {name:18s} {e0_.elapsed_time(e1_) / 30:.4f} ms/call", flush=True)
