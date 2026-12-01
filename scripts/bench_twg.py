"""Benchmark TWG overhead: model-level (fwd+bwd) and per-op breakdown.

Run:
    CUDA_VISIBLE_DEVICES=0 /home/zd/anaconda3/envs/cold/bin/python scripts/bench_twg.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from types import SimpleNamespace

from models.diffusion import Model, WaveletGatedSkip


def make_config(twg_levels):
    model = SimpleNamespace(
        type='cold_diffusion', in_channels=3, out_ch=1, ch=32,
        ch_mult=[1, 2, 3, 4, 5], num_res_blocks=2, attn_resolutions=[22],
        dropout=0.0, var_type='fixedsmall', ema_rate=0.999, ema=True,
        resamp_with_conv=True, twg_levels=list(twg_levels))
    data = SimpleNamespace(image_size=352)
    diffusion = SimpleNamespace(num_diffusion_timesteps=10)
    return SimpleNamespace(model=model, data=data, diffusion=diffusion)


def time_iters(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def bench_model(device):
    print("=== model-level: full fwd+bwd, batch=2, 3ch@352 ===")
    x = torch.randn(2, 3, 352, 352, device=device)
    t = torch.randint(1, 11, (2,), device=device)
    results = {}
    for name, levels in [("twg=[]   ", []), ("twg=[0,1,2]", [0, 1, 2])]:
        torch.manual_seed(0)
        m = Model(make_config(levels)).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=1e-4)

        def step():
            loss = m(x, t).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        dt = time_iters(step)
        n = sum(p.numel() for p in m.parameters())
        results[name] = dt
        print(f"  {name}: {dt*1000:7.1f} ms/iter   params={n/1e6:.2f}M")
        del m, opt
        torch.cuda.empty_cache()
    print(f"  overhead: {(results['twg=[0,1,2]']/results['twg=[]   ']-1)*100:.1f}% "
          f"(+{(results['twg=[0,1,2]']-results['twg=[]   '])*1000:.1f} ms)")


def bench_modules(device):
    print("\n=== single WaveletGatedSkip forward, batch=2 ===")
    # level -> (channels, skip resolution)
    for lvl, (c, res) in {0: (32, 352), 1: (64, 176), 2: (96, 88)}.items():
        m = WaveletGatedSkip(c, temb_channels=128).to(device)
        s = torch.randn(2, c, res, res, device=device)
        temb = torch.randn(2, 128, device=device)

        def fwd():
            m(s, temb)

        dt = time_iters(fwd, warmup=10, iters=50)
        print(f"  level {lvl} ({c}ch@{res}): {dt*1000:6.2f} ms")
        del m
    torch.cuda.empty_cache()


def bench_ops(device):
    print("\n=== per-op breakdown, WaveletGatedSkip level 0 (32ch@352, batch=2) ===")
    m = WaveletGatedSkip(32, temb_channels=128).to(device)
    s = torch.randn(2, 32, 352, 352, device=device)
    temb = torch.randn(2, 128, device=device)
    hf = torch.randn(2, 96, 176, 176, device=device)

    ll, lh, hl, hh = m.dwt(s)
    ll_c, hf_c = ll.clone(), hf.clone()
    hf_c[:, :32], hf_c[:, 32:64], hf_c[:, 64:] = lh, hl, hh

    def full_fwd():
        m(s, temb)

    ops = {
        "dwt conv2d (g=C)": lambda: m.dwt(s),
        "hf_correct: dw3x3(g=96)": lambda: m.hf_correct[0](hf),
        "hf_correct: 1x1 dense": lambda: m.hf_correct[2](hf),
        "gate_conv dw3x3(hf.abs())": lambda: m.gate_conv(hf.abs()),
        "idwt convT2d (g=C)": lambda: m.idwt(ll_c, hf_c[:, :32], hf_c[:, 32:64], hf_c[:, 64:]),
        "full TWG forward": full_fwd,
    }
    for name, fn in ops.items():
        dt = time_iters(fn, warmup=10, iters=50)
        print(f"  {name:28s}: {dt*1000:6.2f} ms")


if __name__ == "__main__":
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    bench_model(device)
    bench_modules(device)
    bench_ops(device)
