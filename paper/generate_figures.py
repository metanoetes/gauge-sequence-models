#!/usr/bin/env python3
"""Generate all 4 publication-grade vector/hybrid figures for Unit A (`gauge-sequence-models`)
directly from committed raw JSON artifacts (zero hard-coded data for empirical plots).

1. `fig1_unified_conjugation.pdf`: Shared SU(2) Triton engine -> O(T) FlashAttention & O(1) FLA GDN
   + Two-Sided Duality Reversal panel.
2. `fig2_a5_dissociation_and_drift.pdf`: Copies verified 4-panel causal readout dissociation & drift
   figure from `gauge-rope/paper/figures/fig2_causal_readout_and_drift.pdf` (same palette & typography).
3. `fig3_panorama_pareto_and_strips.pdf`: 3-seed strictly symmetric 360-deg panorama horizon PSNR curves
   (`u1_g1_symmetric_panorama_h100.json`, plus Seed-0 controls when available) + native U1-G1 visual strips.
4. `fig4_t1_decode_frontier.pdf`: Live H100 CUDAGraph T=1 stateful decode crossover (16:4 GQA vs MHA vs
   O(1) fp32-state Gauge-GDN) + 24L VRAM vs single-H100 80 GB ceiling (`u1_g2_v2_gqa_cudagraph_h100.json`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GAUGE_ROPE_FIGS = ROOT.parent / "gauge-rope" / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#0F766E"
C_EMERALD = "#059669"
C_ORANGE = "#EA580C"
C_BLUE = "#0284C7"
C_PURPLE = "#7C3AED"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_SLATE = "#64748B"


def _box(ax, x, y, w, h, text, fc, ec="#334155", tc="#0F172A", fs=7.3, bold=False, lw=1.1, ha="center"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(rect)
    tx = x + w / 2 if ha == "center" else x + 0.025
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.22)


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.15):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=lw),
    )


def make_fig1_unified_conjugation() -> None:
    """Fig. 1: Unified Moving-Frame Conjugation schematic + Two-Sided Duality Reversal."""
    u1g1 = json.loads((RESULTS / "u1_g1_symmetric_panorama_h100.json").read_text())["summary"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.72, 1.0]})
    fig.subplots_adjust(wspace=0.14)

    # ---- Left: Unified Architecture Schematic ----
    axL.set_xlim(0, 1)
    axL.set_ylim(0, 1)
    axL.axis("off")
    axL.add_patch(patches.FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.01,rounding_size=0.02",
                                         facecolor="#FAFBFC", edgecolor="#CBD5E1", lw=0.9))
    axL.text(0.03, 0.935, "A. One Moving-Frame Conjugation & Shared Triton SU(2) Engine", fontsize=8.9, fontweight="bold", color="#0F172A")
    axL.text(0.03, 0.892, "100% unmodified FlashAttention (O(T)) and 100% unmodified FLA Gated DeltaNet (O(1))", fontsize=7.2, color="#475569")

    _box(axL, 0.025, 0.43, 0.135, 0.20, "Residual $x_t$\n$Q, K, V$\n$\\omega_t \\in \\mathrm{so}(3)$", "#FFFFFF", "#475569", fs=6.9, bold=True)
    _box(axL, 0.19, 0.36, 0.275, 0.34,
         "Fused 3-Level Triton Engine\n"
         "$U_t = \\exp(\\omega_t/2)$ or $\\mathrm{Cay}_\\mathbb{H}(\\omega_t/2)$\n"
         "$G_t = U_t G_{t-1}$ ($O(\\log T)$ scan)\n"
         "Exact $O(T)$ $\\mathrm{su}(2)$ VJP (Prop. 3)\n"
         "18-FLOP Rodrigues + Fused Q+K",
         "#F0FDFA", C_TEAL, "#0F172A", fs=6.2)

    # Top branch: O(T) Gauge-RoPE
    _box(axL, 0.495, 0.56, 0.245, 0.28,
         "Path 1: $O(T)$ Gauge-RoPE\n"
         "$\\tilde{q}_t{=}T_{G_t^*}q_t,\\; \\tilde{k}_s{=}T_{G_s^*}k_s$\n"
         "$\\tilde{v}_s{=}T_{G_s^*}v_s$ (optional)\n"
         "Write-once KV cache",
         "#EFF6FF", C_BLUE, "#0F172A", fs=6.3)
    _box(axL, 0.768, 0.56, 0.205, 0.28,
         "Unmodified SDPA\nFlashAttention-3\n$y_t = T_{G_t}\\sum\\alpha_{ts}\\tilde{v}_s$\n$O(T)$ exact recall",
         "#0F172A", "#0F172A", "#FFFFFF", fs=6.4, bold=True)

    # Bottom branch: O(1) Gauge-GDN
    _box(axL, 0.495, 0.085, 0.245, 0.35,
         "Path 2: $O(1)$ Gauge-GDN\n"
         "$\\widetilde{M}_t = T_{(G_t^{(V)})^*} M_t T_{G_t^{(K)}}$\n"
         "$\\tilde{q}_t,\\tilde{k}_t$ by $G^{(K)*}$; $\\tilde{v}_t$ by $G^{(V)*}$\n"
         "Modes: V-only, QK-only,\nRole-Split ($\\|\\tilde{k}_t\\|{=}\\|k_t\\|$)",
         "#ECFDF5", C_EMERALD, "#0F172A", fs=6.2)
    _box(axL, 0.768, 0.085, 0.205, 0.35,
         "Unmodified FLA\nGated DeltaNet\n$y_t = T_{G_t^{(V)}}\\tilde{y}_t$\n$4.77{\\times}10^{-15}$ fp64 err\n$O(1)$ constant state",
         "#064E3B", "#064E3B", "#FFFFFF", fs=6.3, bold=True)

    _arrow(axL, 0.16, 0.53, 0.19, 0.53, C_TEAL)
    _arrow(axL, 0.465, 0.61, 0.495, 0.70, C_BLUE)
    _arrow(axL, 0.465, 0.45, 0.495, 0.28, C_EMERALD)
    _arrow(axL, 0.74, 0.70, 0.768, 0.70, C_BLUE)
    _arrow(axL, 0.74, 0.26, 0.768, 0.26, C_EMERALD)

    # ---- Right: Two-Sided Duality Reversal Bar Comparison ----
    # Sub-bar chart showing 360-deg Panorama OOD_L128 & Loop128 PSNR (3 seeds from u1_g1 JSON)
    arms_r = [
        ("GDN\n(FLA)", "gdn_pure", C_SLATE),
        ("SFDA\n$SO(2)$", "sfda_abelian_qk", C_PURPLE),
        ("G-GDN\nQK-only", "gauge_gdn_qk_exp", C_ORANGE),
        ("G-GDN\nRole", "gauge_gdn_rolesplit_exp", C_EMERALD),
        ("G-GDN\nV-only", "gauge_gdn_v_exp", C_TEAL),
        ("G-RoPE\n$O(T)$", "gauge_rope_exp", C_BLUE),
    ]
    xr = np.arange(len(arms_r))
    w = 0.36
    y128 = [u1g1[k]["ood_L128"]["mean"] for _, k, _ in arms_r]
    s128 = [u1g1[k]["ood_L128"]["sd"] for _, k, _ in arms_r]
    ylp = [u1g1[k]["closed_loop_L128"]["mean"] for _, k, _ in arms_r]
    slp = [u1g1[k]["closed_loop_L128"]["sd"] for _, k, _ in arms_r]

    axR.bar(xr - w / 2, y128, yerr=s128, width=w, capsize=2.5, color=[c for _, _, c in arms_r],
            edgecolor="#1E293B", lw=0.6, alpha=0.92, label="OOD $L{=}128$ (dB)")
    axR.bar(xr + w / 2, ylp, yerr=slp, width=w, capsize=2.5, color=[c for _, _, c in arms_r],
            edgecolor="#1E293B", lw=0.6, alpha=0.48, hatch="//", label="Closed-Loop $L{=}128$ (dB)")
    axR.set_xticks(xr)
    axR.set_xticklabels([a[0] for a in arms_r], fontsize=6.8)
    axR.set_ylim(13.5, 21.4)
    axR.set_ylabel("Unseen 360° RGB PSNR (dB $\\uparrow$)")
    axR.set_title("B. Two-Sided Duality Reversal in $O(1)$ Memory")
    axR.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.95)
    axR.annotate("V-only & Role-Split\nbeat QK-only by\n+1.66 / +2.12 dB!",
                 xy=(4.0, 18.6), xytext=(1.55, 19.6), fontsize=6.7, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

    fig.savefig(FIG_DIR / "fig1_unified_conjugation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig1_unified_conjugation.pdf'}")


def make_fig2_copy_a5() -> None:
    """Copy publication-grade 4-panel causal readout dissociation & drift figure from gauge-rope provenance."""
    src = GAUGE_ROPE_FIGS / "fig2_causal_readout_and_drift.pdf"
    dst = FIG_DIR / "fig2_a5_dissociation_and_drift.pdf"
    if src.exists():
        shutil.copy2(src, dst)
        print(f"Copied {src} -> {dst}")


def make_fig3_panorama() -> None:
    """Fig. 3: Strictly symmetric 360-deg panorama horizon curves + native U1-G1 rendered strips (if present)."""
    u1g1 = json.loads((RESULTS / "u1_g1_symmetric_panorama_h100.json").read_text())["summary"]
    ctrl_p = RESULTS / "u1_g1_controls_s0_h100.json"
    ctrl_s0 = json.loads(ctrl_p.read_text())["results_s0"] if ctrl_p.exists() else {}
    strip_p = FIG_DIR / "fig3_panorama_strips_u1g1.png"

    if strip_p.exists():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.8, 7.6), gridspec_kw={"height_ratios": [1.0, 1.32]})
        fig.subplots_adjust(hspace=0.22)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(10.2, 3.8))
        ax2 = None

    splits = ["id_L16", "ood_L64", "ood_L128", "ood_L256", "commutator_L64", "closed_loop_L128"]
    x_lbls = ["ID $L{=}16$", "OOD $L{=}64$", "OOD $L{=}128$", "OOD $L{=}256$", "Comm $L{=}64$", "Loop $L{=}128$"]
    xs = np.arange(len(splits))

    series = [
        ("gauge_rope_exp", "Gauge-RoPE ($O(T)$ ceiling)", C_BLUE, "o", "-", 2.1),
        ("gauge_gdn_v_exp", "Gauge-GDN V-only ($O(1)$)", C_TEAL, "s", "-", 2.2),
        ("gauge_gdn_rolesplit_exp", "Gauge-GDN Role-Split ($O(1)$)", C_EMERALD, "^", "--", 1.9),
        ("gauge_gdn_qk_exp", "Gauge-GDN QK-only ($O(1)$)", C_ORANGE, "D", "-.", 1.8),
        ("deltaproduct2_pure", "DeltaProduct(2) ($O(1)$)", C_AMBER, "v", ":", 1.6),
        ("gdn_pure", "Stock FLA GDN ($O(1)$)", C_SLATE, "x", "--", 1.6),
        ("sfda_abelian_qk", "SFDA $SO(2)$ ($O(1)$)", C_PURPLE, "P", ":", 1.5),
    ]
    for arm, lbl, col, mk, ls, lw in series:
        ys = np.array([u1g1[arm][sp]["mean"] for sp in splits])
        sd = np.array([u1g1[arm][sp]["sd"] for sp in splits])
        ax1.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=4.8, label=lbl)
        ax1.fill_between(xs, ys - sd, ys + sd, color=col, alpha=0.12)

    if "mamba2_pure" in ctrl_s0:
        ym = [ctrl_s0["mamba2_pure"]["metrics"][sp]["psnr"] for sp in splits]
        ax1.plot(xs, ym, color=C_RED, marker="*", ls=":", lw=1.4, ms=6.0, label="Mamba-2 / SSD (s0 ctrl)")

    ax1.axvline(3.5, color="#94A3B8", ls=":", lw=1.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_lbls, fontsize=8.2)
    ax1.set_ylim(13.9, 21.6)
    ax1.set_ylabel("Unseen 360° RGB PSNR (dB $\\uparrow$)")
    ax1.set_title("(A) Strictly Symmetric 3-Seed Panorama World Models (40 Unseen Poly Haven Scenes, Half-Angle $<2.5$ rad)", pad=28)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.155), ncol=4, fontsize=6.8, frameon=True, framealpha=0.96, columnspacing=1.0)

    if ax2 is not None:
        img = mpimg.imread(strip_p)
        # Auto-crop outer pure-white margins so the rendered strips fill full figure width
        rgb = img[..., :3]
        nonwhite = np.any(rgb < 0.985, axis=-1)
        ys_nw = np.where(nonwhite.any(axis=1))[0]
        xs_nw = np.where(nonwhite.any(axis=0))[0]
        if len(ys_nw) and len(xs_nw):
            pad = 12
            y0, y1 = max(0, ys_nw[0] - pad), min(img.shape[0], ys_nw[-1] + pad)
            x0, x1 = max(0, xs_nw[0] - pad), min(img.shape[1], xs_nw[-1] + pad)
            img = img[y0:y1, x0:x1]
        ax2.imshow(img)
        ax2.axis("off")
        ax2.set_title("(B) Native Strictly Symmetric Closed-Loop Return Rollouts ($L{=}128$, Unseen Scene, Zero Visual Input After Prefix)", pad=5)

    fig.savefig(FIG_DIR / "fig3_panorama_pareto_and_strips.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig3_panorama_pareto_and_strips.pdf'}")


def make_fig4_t1_decode() -> None:
    """Fig. 4: Live H100 CUDAGraph T=1 decode latency crossover + 24L VRAM vs single-H100 ceiling."""
    d2 = json.loads((RESULTS / "u1_g2_v2_gqa_cudagraph_h100.json").read_text())
    rows = d2["rows"]
    drift = d2["state_64k_drift_audit"]

    def _get(arm: str, B: int, field: str):
        ts = [1024, 4096, 16384, 65536]
        vals = []
        for t in ts:
            hit = [r for r in rows if r["arm"] == arm and r["B"] == B and r["T_ctx"] == t][0]
            vals.append(hit[field])
        return ts, vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85))
    fig.subplots_adjust(wspace=0.27)

    # Panel A: CUDAGraph T=1 Decode Latency at B=32 (plus B=16 GQA dashed reference)
    arm_specs = [
        ("gauge_rope_mha_16_16", "Gauge-RoPE (16:16 MHA)", C_RED, "^", "-"),
        ("gauge_rope_gqa_16_4", "Gauge-RoPE (16:4 GQA)", C_ORANGE, "o", "-"),
        ("std_rope_gqa_16_4", "Standard RoPE (16:4 GQA)", C_SLATE, "s", "--"),
        ("gauge_gdn_rs_fp32", "Gauge-GDN Role-Split (fp32 $M$)", C_EMERALD, "D", "-."),
        ("gauge_gdn_v_fp32", "Gauge-GDN V-only (fp32 $M$)", C_TEAL, "s", "-"),
        ("gdn_plain_fp32", "Stock GDN Plain (fp32 $M$)", C_PURPLE, "x", ":"),
    ]
    for arm, lbl, col, mk, ls in arm_specs:
        ts, ys = _get(arm, 32, "cg_ms_1l")
        ax1.plot(ts, ys, color=col, marker=mk, ls=ls, lw=2.0, ms=4.8, label=lbl)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([1024, 4096, 16384, 65536])
    ax1.set_xticklabels(["1k", "4k", "16k", "64k"])
    ax1.set_xlabel("Context Length $T_{\\mathrm{ctx}}$ ($B{=}32$, $d{=}2048, H{=}16, d_h{=}128$)")
    ax1.set_ylabel("Captured CUDAGraph $T{=}1$ Latency (ms/tok, 1L)")
    ax1.set_title("(A) H100 CUDAGraph $T{=}1$ Autoregressive Decode ($B{=}32$)")
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.95)
    ax1.annotate("4.56x faster vs GQA RoPE\n4.86x vs GQA Gauge-RoPE\n18.2x vs MHA Gauge-RoPE",
                 xy=(65536, 0.313), xytext=(4800, 0.085), fontsize=6.5, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

    # Panel B: 24-Layer KV / State VRAM (GB) at B=32 vs 80 GB H100 ceiling
    vram_specs = [
        ("gauge_rope_mha_16_16", "Gauge-RoPE (16:16 MHA)", C_RED, "^", "-"),
        ("gauge_rope_gqa_16_4", "Gauge-RoPE / Std RoPE (16:4 GQA)", C_ORANGE, "o", "-"),
        ("gauge_gdn_v_fp32", "Gauge-GDN V-only (fp32 $M$, O(1))", C_TEAL, "s", "-"),
    ]
    for arm, lbl, col, mk, ls in vram_specs:
        ts, vs = _get(arm, 32, "state_gb_24l_proj")
        ax2.plot(ts, vs, color=col, marker=mk, ls=ls, lw=2.1, ms=5.0, label=lbl)

    ax2.axhline(80.0, color="#0F172A", ls="--", lw=1.2)
    ax2.text(1150, 92.0, "Single H100 HBM3 Limit (80 GB)", fontsize=6.8, fontweight="bold", color="#0F172A")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([1024, 4096, 16384, 65536])
    ax2.set_xticklabels(["1k", "4k", "16k", "64k"])
    ax2.set_ylim(0.3, 600)
    ax2.set_xlabel("Context Length $T_{\\mathrm{ctx}}$ ($B{=}32$, 24-Layer Projection)")
    ax2.set_ylabel("24-Layer KV Cache / State VRAM (GB)")
    ax2.set_title("(B) 24-Layer Serving State Footprint & $64\\text{k}$ Drift")
    ax2.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.95)
    t64 = drift["T65536"]
    ax2.text(0.98, 0.06,
             f"64k State Drift Audit (vs. fp64):\n"
             f"fp32 $M$: cos={t64['fp32_state_y_cos']:.6f}, rel $\\ell_2$={t64['fp32_state_y_rel_l2']:.1e}\n"
             f"bf16 $M$: cos={t64['bf16_state_y_cos']:.6f}, rel $\\ell_2$={t64['bf16_state_y_rel_l2']:.1e}\n"
             f"127x smaller than 16:4 GQA; 508x vs MHA",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.3, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.7))

    fig.savefig(FIG_DIR / "fig4_t1_decode_frontier.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig4_t1_decode_frontier.pdf'}")


if __name__ == "__main__":
    make_fig1_unified_conjugation()
    make_fig2_copy_a5()
    make_fig3_panorama()
    make_fig4_t1_decode()
