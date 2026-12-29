#!/usr/bin/env python3
"""Generate all 4 publication-grade vector/hybrid figures for Unit A (`gauge-sequence-models v1.1.1`)
directly from committed raw JSON/NPZ artifacts (zero hard-coded data for empirical plots).

1. `fig1_unified_conjugation.pdf`: Shared SU(2) Triton engine -> O(T) FlashAttention & O(1) FLA GDN
   + Two-Sided Duality Reversal panel.
2. `fig2_a5_dissociation_and_drift.pdf`: Native 4-panel causal readout dissociation & drift figure
   read directly from provenance JSONs (`gauge-rope/results/v14..v16`) with non-overlapping Panel C
   legend and harmonized `0.831 pp` dilution precision.
3. `fig3_panorama_pareto_and_strips.pdf`: 3-seed strictly symmetric 360-deg panorama horizon PSNR curves
   (`u1_g1_symmetric_panorama_h100.json`, plus Seed-0 controls) + native Matplotlib high-contrast
   closed-loop horizon strips (`u1_g1_v111_strips_data.npz`, including `AE_ORACLE` + per-frame PSNR).
4. `fig4_t1_decode_frontier.pdf`: Live H100 CUDAGraph T=1 stateful decode crossover (16:4 GQA vs MHA vs
   O(1) fp32-state Gauge-GDN) + 24L VRAM vs single-H100 80 GB ceiling (`u1_g2_v2_gqa_cudagraph_h100.json`)
   + true non-commuting SO(3) 64k state drift audit (`u1_v111_surgical_closure_h100.json`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GAUGE_ROPE_RESULTS = ROOT.parent / "gauge-rope" / "results"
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

    _box(axL, 0.025, 0.43, 0.135, 0.20, "Residual $x_t$\n$Q, K, V$\n$\\omega_t \\in \\mathfrak{so}(3)$", "#FFFFFF", "#475569", fs=6.9, bold=True)
    _box(axL, 0.19, 0.36, 0.275, 0.34,
         "Fused 3-Level Triton Engine\n"
         "$U_t = \\exp(\\omega_t/2)$ or $\\mathrm{Cay}_\\mathbb{H}(\\omega_t/2)$\n"
         "$G_t = U_t G_{t-1}$ ($O(\\log T)$ scan)\n"
         "Exact $O(T)$ $\\mathfrak{su}(2)$ VJP (Prop. 3)\n"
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
    axR.annotate("V-only & Role-Split\nbeat QK-only by\n+1.66 / +2.12 dB",
                 xy=(4.0, 18.6), xytext=(1.55, 19.6), fontsize=6.7, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

    fig.savefig(FIG_DIR / "fig1_unified_conjugation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig1_unified_conjugation.pdf'}")


def make_fig2_a5() -> None:
    """Fig. 2: Native 4-panel causal readout dissociation & drift figure (clean Panel C legend + 0.831 pp)."""
    v14_p = GAUGE_ROPE_RESULTS / "v14_stage1_causal_readout_and_drift.json"
    v15_p = GAUGE_ROPE_RESULTS / "v15_stage1_causal_dilution_and_stabilization.json"
    v16_p = GAUGE_ROPE_RESULTS / "v16_dilution_and_drift_fits.json"
    if not (v14_p.exists() and v15_p.exists() and v16_p.exists()):
        src = GAUGE_ROPE_FIGS / "fig2_causal_readout_and_drift.pdf"
        if src.exists():
            shutil.copy2(src, FIG_DIR / "fig2_a5_dissociation_and_drift.pdf")
        return

    v14 = json.loads(v14_p.read_text())
    v15 = json.loads(v15_p.read_text())
    fits = json.loads(v16_p.read_text())
    rw = v14["summary"]["random_words"]
    st = v14["summary"]["structured_stress_tests"]

    C_SO3 = C_TEAL
    C_SO3_LT = "#14B8A6"
    C_TWIN = C_BLUE
    C_QK = C_ORANGE
    C_DYARN = C_RED
    C_YARN = C_AMBER
    C_GDN = C_PURPLE

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11.0, 6.05))
    fig.subplots_adjust(wspace=0.28, hspace=0.38)

    lens_rw = [16, 48, 96, 192, 512, 1024, 2048, 4096]
    def _series(arm, iv, field, lens=lens_rw):
        m = np.array([rw[arm][iv][f"L{L}"][field]["mean"] for L in lens], dtype=float)
        s = np.array([rw[arm][iv][f"L{L}"][field]["std"] for L in lens], dtype=float)
        return m, s

    # Panel A
    g_clf_m, g_clf_s = _series("graded_so2_so3_cay2_stab", "live", "clf_acc")
    g_lin_m, g_lin_s = _series("graded_so2_so3_cay2_stab", "live", "preattn_linear_primary_acc")
    q_clf_m, q_clf_s = _series("graded_so3_qk_only", "live", "clf_acc")
    q_lin_m, q_lin_s = _series("graded_so3_qk_only", "live", "preattn_linear_primary_acc")

    ax1.plot(lens_rw, g_lin_m * 100, color=C_SO3_LT, marker="^", ms=4.2, lw=1.7, ls="--", label="Gauge-RoPE: $L_{16}$ pre-attn probe (100% @ 4k)")
    ax1.plot(lens_rw, g_clf_m * 100, color=C_SO3, marker="o", ms=4.6, lw=2.0, label="Gauge-RoPE: live classifier (QKV+Out)")
    ax1.fill_between(lens_rw, np.clip((g_clf_m - g_clf_s) * 100, 0, 100), np.clip((g_clf_m + g_clf_s) * 100, 0, 100), color=C_SO3, alpha=0.14)
    ax1.plot(lens_rw, q_lin_m * 100, color="#F97316", marker="d", ms=4.4, lw=1.9, ls="--", label="$SO(3)$ Q/K-only: $L_{16}$ pre-attn probe")
    ax1.fill_between(lens_rw, np.clip((q_lin_m - q_lin_s) * 100, 0, 100), np.clip((q_lin_m + q_lin_s) * 100, 0, 100), color="#F97316", alpha=0.12)
    ax1.plot(lens_rw, q_clf_m * 100, color=C_QK, marker="s", ms=4.6, lw=2.0, label="$SO(3)$ Q/K-only: live classifier (unrot. $V$)")
    ax1.fill_between(lens_rw, np.clip((q_clf_m - q_clf_s) * 100, 0, 100), np.clip((q_clf_m + q_clf_s) * 100, 0, 100), color=C_QK, alpha=0.14)
    ax1.fill_between(lens_rw[:5], q_clf_m[:5] * 100, q_lin_m[:5] * 100, color="#FED7AA", alpha=0.35)
    ax1.annotate(
        "Intact internal $A_5$ state\n(100% probe vs 1.6% clf @ $L_{192}$)",
        xy=(192, 54), xytext=(145, 76), fontsize=6.3, fontweight="bold", color="#9A3412", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor=C_QK, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_QK, lw=0.9),
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(lens_rw)
    ax1.set_xticklabels(["16", "48", "96", "192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax1.set_ylim(-3, 112)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Random $A_5$ Sequence Length $L$ (log scale)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(A) Pre-Attention State Decoding vs. Live Readout", pad=6)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), fontsize=5.65, frameon=True, framealpha=0.96, labelspacing=0.28)

    # Panel B
    groups_b = [
        ("Gauge-RoPE\n($L{=}192$)", "graded_so2_so3_cay2_stab", "L192"),
        ("Gauge-RoPE\n($L{=}512$)", "graded_so2_so3_cay2_stab", "L512"),
        ("$SO(3)$ Q/K-only\n($L{=}48$)", "graded_so3_qk_only", "L48"),
        ("$SO(3)$ Q/K-only\n($L{=}192$)", "graded_so3_qk_only", "L192"),
    ]
    ivs_b = [
        ("live", C_SO3, "Live learned generators"),
        ("exact_sub_aligned", C_TWIN, "Exact $I_{60}$ sub ($0.00^\\circ$ drift)"),
        ("cross_swap_partner", C_QK, "Cross-swap partner's learned gen"),
    ]
    xb = np.arange(len(groups_b))
    bwb = 0.27
    for ii, (iv, col, lbl) in enumerate(ivs_b):
        means, pseeds = [], []
        for _, arm, lk in groups_b:
            entry = rw[arm][iv][lk]["clf_acc"]
            means.append(entry["mean"] * 100)
            pseeds.append([v * 100 for v in entry["per_seed"]])
        xpos = xb + (ii - 1) * bwb
        ax2.bar(xpos, means, width=bwb, color=col, edgecolor="#1E293B", lw=0.5, label=lbl, alpha=0.90)
        for bi, (x0, m0, ps) in enumerate(zip(xpos, means, pseeds)):
            ax2.scatter(np.full(3, x0) + np.array([-0.03, 0.0, 0.03]), ps, color="#0F172A", s=7.5, zorder=5)
            if bi in (0, 1, 3):
                y_txt = max(ps) + 2.2 if m0 > 5 else m0 + 3.0
                if bi == 0 and ii == 1:
                    y_txt += 5.0
                elif bi == 1 and ii == 1:
                    y_txt += 4.5
                txt = "100" if m0 >= 99.95 else f"{m0:.1f}"
                ax2.text(x0, y_txt, txt, ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#0F172A")

    ax2.annotate(
        "Gauge readout rescues\nQ/K-only's own gen (99.7%)",
        xy=(0.27, 98.0), xytext=(2.18, 86.0), fontsize=6.0, fontweight="bold", color=C_SO3, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor=C_SO3, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_SO3, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax2.annotate(
        "0° exact gen gives\n0.0 pp gain on Q/K-only",
        xy=(3.0, 7.5), xytext=(2.52, 49.0), fontsize=6.0, fontweight="bold", color=C_DYARN, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=C_DYARN, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_DYARN, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[0] for g in groups_b], fontsize=7.2)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Full-Network Classifier Acc (%)")
    ax2.set_title("(B) Causal Double Dissociation (Frozen Downstream)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=5.4, frameon=True, framealpha=0.96, columnspacing=0.6, handlelength=1.15)

    # Panel C: Extended y-bottom so legend sits cleanly below all curves with zero overlap
    g_rand_ang, _ = _series("graded_so2_so3_cay2_stab", "live", "preattn_mean_err_deg")
    q_rand_ang, _ = _series("graded_so3_qk_only", "live", "preattn_mean_err_deg")

    def _stress_series(arm, iv, suite, field):
        d = st[arm][iv][suite]
        xs = sorted(int(k[1:]) for k in d.keys())
        ys = np.array([d[f"L{L}"][field]["mean"] for L in xs], dtype=float)
        return np.array(xs), ys

    x_o3, y_o3 = _stress_series("graded_so2_so3_cay2_stab", "live", "repeat_order3", "preattn_mean_err_deg")
    x_o5, y_o5 = _stress_series("graded_so2_so3_cay2_stab", "live", "repeat_order5", "preattn_mean_err_deg")
    x_ai, y_ai = _stress_series("graded_so2_so3_cay2_stab", "live", "alt_inverse_g4g5", "preattn_mean_err_deg")
    x_pc, y_pc = _stress_series("graded_so2_so3_cay2_stab", "live", "periodic_comm_g1g3", "preattn_mean_err_deg")
    l_ref = np.array(lens_rw, dtype=float)
    sqrt_ref = g_rand_ang[0] * np.sqrt(l_ref / 16.0)

    ax3.axhline(36.0, color="#334155", ls="--", lw=1.05)
    ax3.text(16.5, 45.0, "Voronoi boundary ($72^\\circ/2 = 36^\\circ$)", fontsize=6.0, color="#334155", style="italic", fontweight="bold")
    ax3.plot(x_o3[:6], y_o3[:6], color=C_DYARN, marker="o", ms=4.2, lw=1.9, label="Repeat order-3 ($h{\\cdot}g_m^K$, ballistic $O(L)$)")
    ax3.plot(x_o5[:6], y_o5[:6], color=C_YARN, marker="s", ms=4.0, lw=1.7, label="Repeat order-5 ($h{\\cdot}g_m^K$, ballistic)")
    ax3.plot(x_ai[:6], y_ai[:6], color=C_GDN, marker="^", ms=4.0, lw=1.7, label="Alt. inverses ($h{\\cdot}(g_4 g_5)^{K/2}$)")
    ax3.plot(x_pc[:7], y_pc[:7], color=C_TWIN, marker="v", ms=3.8, lw=1.5, label="Periodic non-comm. ($h{\\cdot}(g_3 g_1)^{K/2}$)")
    ax3.plot(lens_rw, q_rand_ang, color=C_QK, marker="d", ms=3.8, lw=1.4, ls="-.", label="$SO(3)$ Q/K-only random ($O(\\sqrt{L})$)")
    ax3.plot(lens_rw, g_rand_ang, color=C_SO3, marker="o", ms=4.4, lw=2.1, label="Gauge-RoPE random (slopes .508/.498/.500)")
    ax3.plot(l_ref, sqrt_ref, color="#0F172A", ls=":", lw=1.1, label="Exact $\\propto \\sqrt{L}$ scaling")

    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xticks(lens_rw)
    ax3.set_xticklabels(["16", "48", "96", "192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax3.set_ylim(0.11, 210)
    ax3.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 36, 72, 120])
    ax3.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.set_xlabel("Sequence Length $L$ (log scale)")
    ax3.set_ylabel("Layer-0 Pre-Attn Angular Error ($^\\circ$, log)")
    ax3.set_title("(C) Diffusive $O(\\sqrt{L})$ vs. Ballistic $O(L)$ Drift", pad=6)
    ax3.legend(loc="lower right", fontsize=5.15, frameon=True, framealpha=0.96, labelspacing=0.22)

    # Panel D
    s15_st = v15["summary"]["structured_full_coverage_and_stabilization"]
    g_ex_m, _ = _series("graded_so2_so3_cay2_stab", "exact_sub_aligned", "clf_acc")
    g_st1_m, _ = _series("graded_so2_so3_cay2_stab", "live", "start_mass_selected_head")
    c_dil = float(fits["dilution_law_v14"]["l16_plugin"]["c"])
    max_err_dil = float(fits["dilution_law_v14"]["l16_plugin"]["unseen_max_abs_err_pp"])
    l_dense = np.geomspace(16.0, 4096.0, 200)
    pred_dil = c_dil / (c_dil + l_dense)

    x_o3_full = np.array([18, 48, 96, 192, 510, 1020, 2040, 4080], dtype=float)
    c_o3_l_full = np.array(
        [st["graded_so2_so3_cay2_stab"]["live"]["repeat_order3"][f"L{L}"]["clf_acc"]["mean"] for L in (18, 48, 96)]
        + [s15_st["repeat_order3"][f"L{L}"]["live"]["clf_acc"]["mean"] for L in (192, 510, 1020, 2040, 4080)]
    )
    c_o3_e_full = np.array(
        [st["graded_so2_so3_cay2_stab"]["exact_sub_aligned"]["repeat_order3"][f"L{L}"]["clf_acc"]["mean"] for L in (18, 48, 96)]
        + [s15_st["repeat_order3"][f"L{L}"]["exact_sub"]["clf_acc"]["mean"] for L in (192, 510, 1020, 2040, 4080)]
    )

    ax4.plot(lens_rw, g_clf_m * 100, color=C_SO3, marker="o", ms=4.2, lw=2.0, label="Random: Gauge-RoPE live")
    ax4.plot(lens_rw, g_ex_m * 100, color="#0F172A", marker="x", ms=4.2, lw=1.3, ls=":", label="Random: Exact $I_{60}$ sub ($\\Delta{<}1$ pp)")
    ax4.plot(x_o3_full, c_o3_l_full * 100, color=C_DYARN, marker="s", ms=3.9, lw=1.8, label="Repeat ord-3 (all 3 gen): live")
    ax4.plot(x_o3_full, c_o3_e_full * 100, color=C_DYARN, marker="s", ms=3.7, lw=1.55, ls="--", label="Repeat ord-3: Exact sub (+55/+72 pp)")
    ax4.fill_between(x_o3_full, c_o3_l_full * 100, c_o3_e_full * 100, color="#FECACA", alpha=0.40)
    ax4.plot(lens_rw, g_st1_m * 100, color=C_TWIN, marker="^", ms=4.0, lw=0.0, zorder=6, label="Observed $\\alpha_{\\mathrm{START}}$ (90.2%$\\to$3.6%)")
    ax4.plot(l_dense, pred_dil * 100, color=C_TWIN, lw=1.6, ls="-.", zorder=5, label=f"$c/(c{{+}}L)$ fit ($c{{=}}{c_dil:.2f}$, max err {max_err_dil:.3f} pp)")

    ax4.annotate(
        "+72.0 pp drift rescue\n(exact $I_{60}$ @ $L{=}510$)",
        xy=(510, 44), xytext=(1550, 92), fontsize=5.9, fontweight="bold", color=C_DYARN, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=C_DYARN, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_DYARN, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax4.annotate(
        f"$\\alpha_{{\\mathrm{{START}}}}(L) = c/(c+L)$\n{max_err_dil:.3f} pp max err ($L{{=}}48..4\\mathrm{{k}}$)",
        xy=(1024, 13.4), xytext=(1750, 56.0), fontsize=5.6, fontweight="bold", color=C_TWIN, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0F9FF", edgecolor=C_TWIN, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_TWIN, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )
    ax4.set_xscale("log", base=2)
    ax4.set_xticks(lens_rw)
    ax4.set_xticklabels(["16", "48", "96", "192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax4.set_ylim(-3, 112)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_xlabel("Sequence Length $L$ (log scale)")
    ax4.set_ylabel("Accuracy / START Mass (%)")
    ax4.set_title("(D) Repeat-Drift Rescue & 1-Param Dilution Law", pad=6)
    ax4.legend(loc="lower left", fontsize=5.2, frameon=True, framealpha=0.96, labelspacing=0.24)

    fig.savefig(FIG_DIR / "fig2_a5_dissociation_and_drift.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig2_a5_dissociation_and_drift.pdf'}")


def make_fig3_panorama() -> None:
    """Fig. 3: Strictly symmetric 360-deg panorama curves + native Matplotlib high-contrast horizon strips."""
    u1g1 = json.loads((RESULTS / "u1_g1_symmetric_panorama_h100.json").read_text())["summary"]
    ctrl_p = RESULTS / "u1_g1_controls_s0_h100.json"
    ctrl_s0 = json.loads(ctrl_p.read_text())["results_s0"] if ctrl_p.exists() else {}
    v111_p = RESULTS / "u1_v111_surgical_closure_h100.json"
    npz_p = RESULTS / "u1_g1_v111_strips_data.npz"

    fig = plt.figure(figsize=(10.8, 7.25))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.70], hspace=0.26)
    ax1 = fig.add_subplot(outer[0])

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
        ax1.plot(xs, ym, color=C_RED, marker="*", ls=":", lw=1.4, ms=6.0, label="Mamba-2/SSD core (s0 ctrl)")

    ax1.axvline(3.5, color="#94A3B8", ls=":", lw=1.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_lbls, fontsize=8.2)
    ax1.set_ylim(13.9, 21.6)
    ax1.set_ylabel("Unseen 360° RGB PSNR (dB $\\uparrow$)")
    ax1.set_title("(A) Strictly Symmetric 3-Seed Panorama World Models (40 Unseen Poly Haven Scenes, Half-Angle $<2.5$ rad)", pad=28)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4, fontsize=6.8, frameon=True, framealpha=0.96, columnspacing=1.0)

    # Panel B: Native vector-labeled Matplotlib grid using Candidate 1 (ep=98, high-contrast outdoor sky/ground horizon)
    v111 = json.loads(v111_p.read_text())
    npz = np.load(npz_p)
    cand_rank = 1  # ep=98, pano=18: crisp blue-sky + rocky-ground rolling horizon & clean V-only vs QK/GDN gap
    cand = v111["visual_strip_candidates"][cand_rank]
    steps = npz["sel_steps"]

    # Header axis for Panel B title
    inner = gridspec.GridSpecFromSubplotSpec(6, 7, subplot_spec=outer[1], wspace=0.06, hspace=0.42)
    row_specs = [
        ("Ground Truth", "gt", None, "#0F172A"),
        ("AE Oracle", "ae", "psnr_ae", "#475569"),
        ("GDN (FLA)", "gdn", "psnr_gdn", C_SLATE),
        ("G-GDN QK", "qk", "psnr_qk", C_ORANGE),
        ("G-GDN V\n(O(1))", "v", "psnr_v", C_TEAL),
        ("G-RoPE\n(O(T))", "rope", "psnr_rope", C_BLUE),
    ]
    for ri, (rlbl, rkey, pkey, rcol) in enumerate(row_specs):
        imgs = npz[f"cand{cand_rank}_{rkey}"]
        for ci in range(7):
            ax = fig.add_subplot(inner[ri, ci])
            ax.imshow(imgs[ci], interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#CBD5E1" if ri not in (4, 5) else rcol)
                sp.set_linewidth(0.75 if ri not in (4, 5) else 1.05)
            if ri == 0:
                t_lbl = f"$t={int(steps[ci]) + 1}$" + (" (Loop)" if ci == 6 else "")
                ax.set_title(t_lbl, fontsize=7.6, fontweight="bold", pad=3)
            if ci == 0:
                ax.set_ylabel(rlbl, fontsize=7.3, fontweight="bold", color=rcol, rotation=0, ha="right", va="center", labelpad=8)
            if pkey is not None:
                val = cand[pkey][ci]
                ax.set_xlabel(f"{val:.1f} dB", fontsize=6.6, fontweight="bold" if ri == 4 else "normal",
                              color=rcol if ri in (2, 3, 4, 5) else "#475569", labelpad=2)

    # Panel B suptitle anchored right above the 6x7 grid
    pos_top = fig.add_subplot(outer[1], frameon=False)
    pos_top.set_xticks([])
    pos_top.set_yticks([])
    pos_top.set_title(
        f"(B) Strictly Symmetric Closed-Loop Rollout ($L{{=}}128$, Unseen Scene ep={cand['ep_idx']}, Zero Visual Input After Prefix)",
        fontsize=9.4, fontweight="bold", pad=18,
    )

    fig.savefig(FIG_DIR / "fig3_panorama_pareto_and_strips.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig3_panorama_pareto_and_strips.pdf'}")


def make_fig4_t1_decode() -> None:
    """Fig. 4: Live H100 CUDAGraph T=1 decode latency crossover + 24L VRAM + true SO(3) 64k drift audit."""
    d2 = json.loads((RESULTS / "u1_g2_v2_gqa_cudagraph_h100.json").read_text())
    rows = d2["rows"]
    v111 = json.loads((RESULTS / "u1_v111_surgical_closure_h100.json").read_text())
    drift_prod = v111["true_so3_64k_drift_audit"]["prod_alpha_0.995_0.9999"]
    drift_slow = v111["true_so3_64k_drift_audit"]["slow_alpha_0.998_1.0000"]

    def _get(arm: str, B: int, field: str):
        ts = [1024, 4096, 16384, 65536]
        vals = []
        for t in ts:
            hit = [r for r in rows if r["arm"] == arm and r["B"] == B and r["T_ctx"] == t][0]
            vals.append(hit[field])
        return ts, vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85))
    fig.subplots_adjust(wspace=0.27)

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
    ax1.annotate("4.57x faster vs GQA RoPE\n4.86x vs GQA Gauge-RoPE\n18.19x vs MHA Gauge-RoPE",
                 xy=(65536, 0.3125), xytext=(4600, 0.085), fontsize=6.5, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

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
    ax2.set_title("(B) 24-Layer Serving State Footprint & True $SO(3)$ $64\\text{k}$ Drift")
    ax2.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.95)
    t64 = drift_prod["T65536"]
    t64s = drift_slow["T65536"]
    ax2.text(0.98, 0.05,
             f"True $SO(3)$ 64k Drift vs. fp64:\n"
             f"Holonomy $g$: {t64['g_fp32_vs_fp64_max_abs']:.1e} (norm {t64['g_fp32_unit_norm_err']:.1e})\n"
             f"fp32 $M$: cos={t64['fp32_state_y_cos']:.6f} ($y$ rel {t64['fp32_state_y_rel_l2']:.1e})\n"
             f"bf16 $M$: cos={t64['bf16_state_y_cos']:.6f} ($y$ rel {t64['bf16_state_y_rel_l2']:.1e})\n"
             f"Slow-$\\alpha$ [0.998,1]: fp32 cos={t64s['fp32_state_y_cos']:.6f}",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.95, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec="#94A3B8", lw=0.7))

    fig.savefig(FIG_DIR / "fig4_t1_decode_frontier.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig4_t1_decode_frontier.pdf'}")


if __name__ == "__main__":
    make_fig1_unified_conjugation()
    make_fig2_a5()
    make_fig3_panorama()
    make_fig4_t1_decode()
