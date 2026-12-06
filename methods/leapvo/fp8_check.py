"""Quick check before the full fp8 run (02.11): does torchao fp8 actually hit fp8 GEMMs (aten::_scaled_mm) inside
LEAP-VO's tracker under fp16 autocast, and how close are its outputs to fp16?  Random frames, real weights.

    python methods/leapvo/fp8_check.py --leap ~/vb/leapvo --weights ~/vb/weights/leap_kernel.pth
"""
import argparse
import copy
import sys
import time

import torch
from omegaconf import OmegaConf

ap = argparse.ArgumentParser()
ap.add_argument("--leap", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--T", type=int, default=12, help="frames per tracker call (slam.S_slam in configs/demo.yaml)")
ap.add_argument("--N", type=int, default=1200, help="query points (~100 patches x 12 frames)")
a = ap.parse_args()
sys.path.insert(0, a.leap); sys.path.insert(0, f"{a.leap}/main")
from main.leap.leap_kernel import LeapKernel  # noqa: E402

cfg = OmegaConf.load(f"{a.leap}/configs/demo.yaml")
cfg.model.init_dir = a.weights
net = LeapKernel(cfg=cfg, stride=cfg.model.stride).cuda()
sd = torch.load(a.weights, map_location="cuda:0")
sd = sd.get("model", sd)
net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
net.eval()
S, (H, W) = a.T, (384, 512)                                       # upstream resizes the window to interp_shape
torch.manual_seed(0)
rgbs = torch.rand(1, S, 3, H, W, device="cuda") * 255
q = torch.cat([torch.randint(0, S, (1, a.N, 1), device="cuda").float(), torch.rand(1, a.N, 2, device="cuda") * torch.tensor([W, H], device="cuda")], -1)


def run(m, dt, n=5):
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        out = m(rgbs, q, iters=cfg.model.I)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            out = m(rgbs, q, iters=cfg.model.I)
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) / n


def first_tensor(o):
    while isinstance(o, (list, tuple)):
        o = o[0]
    return o.float()


from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, PerTensor, quantize_  # noqa: E402
ok16 = lambda m, fqn: isinstance(m, torch.nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0
print("fp8-eligible Linear:", sum(ok16(m, "") for m in net.modules()), "of", sum(isinstance(m, torch.nn.Linear) for m in net.modules()))
with torch.no_grad():
    ref = first_tensor(net(rgbs, q, iters=cfg.model.I))                      # fp32 reference
res = {}
import os  # noqa: E402
VARS = [("fp16", torch.float16, None, False), ("fp8_tensor_fp16", torch.float16, PerTensor(), False),
        ("fp16_compiled", torch.float16, None, True), ("fp8_tensor_fp16_compiled", torch.float16, PerTensor(), True)]
if os.environ.get("ALL"):
    VARS += [("bf16", torch.bfloat16, None, False), ("fp8_row_bf16", torch.bfloat16, PerRow(), False)]
for name, dt, gran, comp in VARS:
    m = copy.deepcopy(net)
    if gran is not None:
        m = m.to(dt)
        quantize_(m, Float8DynamicActivationFloat8WeightConfig(granularity=gran), filter_fn=ok16)
    if comp:                                     # the transformer only: fuses the per-call fp8 casts/scales into the GEMMs
        m.updateformer = torch.compile(m.updateformer, dynamic=True)
    try:
        out, t = run(m, dt)
    except Exception as e:
        print(name, "FAILED", repr(e)[:300]); continue
    d = (first_tensor(out) - ref).abs()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr:
        run(m, dt, n=1)
    ev = pr.key_averages()
    tot = sum(e.self_device_time_total for e in ev) / 1e3
    top = sorted(((e.key[:40], round(e.self_device_time_total / 1e3, 1)) for e in ev), key=lambda x: -x[1])[:6]
    has8 = any("scaled_mm" in e.key or "f8" in e.key.lower() or "fp8" in e.key.lower() for e in ev)
    res[name] = t
    print(f"{name:16s} {t * 1e3:7.1f} ms/call  vs fp32 tracks: mean {d.mean():.3f} max {d.max():.2f} px  fp8 kernels: {has8}  "
          f"gpu {tot:.0f} ms, top {top}", flush=True)
print("speed-up vs fp16:", {k: round(res["fp16"] / v, 2) for k, v in res.items()})
