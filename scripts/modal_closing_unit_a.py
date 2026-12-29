"""Pre-Registered Modal H100 Closing Runner for Unit A (`PREREG_UNIFIED_V1.md`).

Two focused, budgeted experiments closing the last empirical gaps before drafting the 10-page
unified `Gauge-RoPE + Gauge-GDN` flagship manuscript:
- `bench_decode_t1` (Exp 2, < $0.50): Live H100 `T=1` stateful autoregressive decode latency &
  allocated KV/state VRAM for `O(T)` `GaugeRoPELayer` vs `O(1)` `GaugeGDNLayer` (`d=2048, H=16, d_head=128`,
  `bf16`, `T_ctx in {1k, 4k, 16k, 64k}`, `B in {1, 8, 16, 32}`).
- `train_symmetric_panorama` (Exp 1, ~$5.50): 3-seed strictly symmetric 360° panorama confirmation
  using `SymmetricPanoramaWorldModel(input_mode="symmetric_residual")` (zero `x_embed` skip bypass,
  half-angle `quat_exp` strictly `< 2.5 rad < pi`) + optional `symmetric_skip` baseline sensitivity check.

Usage:
    modal run scripts/modal_closing_unit_a.py --exp decode
    modal run scripts/modal_closing_unit_a.py --exp panorama --seeds 0,1,2
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "gauge-seq-unit-a-closing"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("gauge-gdn-panoramas-v1", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26",
        "triton>=3.1.0",
        "flash-linear-attention",
    )
    .add_local_dir("gauge_seq", remote_path="/root/gauge_seq")
)


@app.function(image=image, gpu="H100", timeout=1800)
def bench_decode_t1_h100() -> Dict[str, Any]:
    """Exp 2 (`PREREG_UNIFIED_V1.md` U1-G2): Exact `T=1` stateful decode latency & KV/state VRAM on H100."""
    import sys

    sys.path.insert(0, "/root")
    import torch
    from gauge_seq import GaugeGDNLayer, GaugeRoPELayer

    device = torch.device("cuda")
    dtype = torch.bfloat16
    d_model, n_heads = 2048, 16
    n_layers_proj = 24

    torch.manual_seed(0)
    models = {
        "gauge_rope_qkv": GaugeRoPELayer(d_model, n_heads, n_vault_heads=4, covariant_v=True).to(device, dtype).eval(),
        "gauge_gdn_v_exp": GaugeGDNLayer(d_model, n_heads, mode="v_only").to(device, dtype).eval(),
        "gauge_gdn_rolesplit": GaugeGDNLayer(d_model, n_heads, mode="rolesplit").to(device, dtype).eval(),
        "gdn_plain": GaugeGDNLayer(d_model, n_heads, mode="plain").to(device, dtype).eval(),
    }

    rows: List[Dict[str, Any]] = []
    t0_all = time.time()
    for B in (1, 8, 16, 32):
        for T_ctx in (1024, 4096, 16384, 65536):
            x_1 = torch.randn(B, 1, d_model, device=device, dtype=dtype)
            for name, layer in models.items():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    with torch.no_grad():
                        if isinstance(layer, GaugeRoPELayer):
                            cache = layer.allocate_cache(B, T_ctx + 16, device, dtype)
                            cache.k_cache[:, :, :T_ctx, :].normal_()
                            cache.v_cache[:, :, :T_ctx, :].normal_()
                            cache.length = T_ctx
                            state_mb_1l = cache.allocated_bytes() / (1024.0 * 1024.0)
                            # Warmup
                            for _ in range(5):
                                cache.length = T_ctx
                                layer.step_decode(x_1, cache)
                            torch.cuda.synchronize()
                            n_rep = 25
                            ts = time.perf_counter()
                            for _ in range(n_rep):
                                cache.length = T_ctx
                                layer.step_decode(x_1, cache)
                            torch.cuda.synchronize()
                            ms = (time.perf_counter() - ts) * 1000.0 / n_rep
                        else:
                            state = layer.allocate_state(B, device, dtype)
                            state_mb_1l = state.allocated_bytes() / (1024.0 * 1024.0)
                            for _ in range(5):
                                layer.step_decode(x_1, state)
                            torch.cuda.synchronize()
                            n_rep = 25
                            ts = time.perf_counter()
                            for _ in range(n_rep):
                                layer.step_decode(x_1, state)
                            torch.cuda.synchronize()
                            ms = (time.perf_counter() - ts) * 1000.0 / n_rep
                    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    rows.append(
                        {
                            "arm": name,
                            "B": B,
                            "T_ctx": T_ctx,
                            "ms_per_tok_1l": round(ms, 4),
                            "tok_per_s_1l": round(B * 1000.0 / ms, 1),
                            "state_mb_1l": round(state_mb_1l, 2),
                            "state_gb_24l_proj": round(state_mb_1l * n_layers_proj / 1024.0, 3),
                            "peak_mb_1l": round(peak_mb, 2),
                            "oom": False,
                        }
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({"arm": name, "B": B, "T_ctx": T_ctx, "oom": True})

    elapsed_s = round(time.time() - t0_all, 1)
    return {
        "experiment": "U1-G2_t1_decode_h100",
        "d_model": d_model,
        "n_heads": n_heads,
        "d_head": d_model // n_heads,
        "elapsed_s": elapsed_s,
        "est_cost_usd": round(elapsed_s / 3600.0 * 4.30, 4),
        "rows": rows,
    }


@app.local_entrypoint()
def main(exp: str = "decode") -> None:
    if exp == "decode":
        res = bench_decode_t1_h100.remote()
        out = Path("results") / "u1_g2_t1_decode_h100.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved {out} ({res['elapsed_s']}s, ~${res['est_cost_usd']:.3f})")
    else:
        raise ValueError(f"Unsupported exp={exp}; pass --exp decode")
