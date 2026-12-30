---
name: verify-gauge-seq
description: >-
  Adversarial pre-flight verification for gauge-sequence-models (SO(3) Gauge-RoPE + Gauge-GDN).
  Use before committing/shipping changes, updating the manuscript, or launching paid Modal H100 runs (skip for typo-only prose edits).
---

# Verify `gauge-sequence-models`

Run this skill from the `gauge-sequence-models` repository root whenever `gauge_seq/`, `scripts/`, `paper/`, or provenance files change.

## Steps

1. **Run the 3-gate verification script**:
   ```bash
   PYTHONPATH=. python3 .agents/skills/verify-gauge-seq/scripts/verify_repo.py
   ```
   *(If `pytest` is installed in a sibling venv, pass that Python interpreter, e.g. `../state-gated-rope/.venv/bin/python`.)*

   This enforces:
   - **Gate 1 (Frozen Artifact & Vendored SHA-256 Integrity):** `PREREG_UNIFIED_V1.md` and committed `results/u1_*.{json,npz}` match `origin/main` verbatim, and all 23 vendored predecessor JSONs match `results/carried_predecessors/SHA256SUMS.txt`.
   - **Gate 2 (Math, Kernel Parity & Panorama Symmetry Suite):** Runs all 38 tests in `tests/` (`fp64` Prop. 2 `< 1e-13`, `T=1` decode parity, in-place `CUDAGraph` holonomy mutation, and strict zero `x_embed` skip bypass across all 8 panorama arms).
   - **Gate 3 (Standalone Reproducibility, Citation Bijection & Double-Blind Hygiene):** Verifies `paper/generate_figures.py` has zero sibling `../` path reads, `paper/main.tex` ↔ `paper/main.bbl` has exact 1-to-1 citation sync, and `\anonymoustrue` compiles cleanly with 0 author/repo leaks in both `.bbl` and PDF text.

2. **Report concrete evidence**:
   State exact commands run, each gate's outcome, test pass count + wall time, and any failure verbatim.
