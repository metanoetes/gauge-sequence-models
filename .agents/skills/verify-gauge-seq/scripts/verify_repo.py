#!/usr/bin/env python3
"""3-gate adversarial pre-flight verifier for `gauge-sequence-models` (Unit A).

Usage:
    python3 .agents/skills/verify-gauge-seq/scripts/verify_repo.py [--skip-pdf]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[4]


def _run(cmd: list[str], cwd: pathlib.Path = ROOT, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, check=check, text=True, capture_output=True)


def gate_1_frozen_and_sha256() -> None:
    print("\n=== Gate 1: Frozen Pre-Registration, Raw H100 JSONs & Vendored SHA-256 ===")
    # Check frozen files against origin/main if available
    ref = _run(["git", "rev-parse", "--verify", "origin/main"], check=False)
    if ref.returncode == 0:
        tracked = _run(
            ["git", "ls-tree", "-r", "--name-only", "origin/main", "--", "PREREG_UNIFIED_V1.md", "results/"],
            check=True,
        ).stdout.splitlines()
        frozen = [p for p in tracked if p == "PREREG_UNIFIED_V1.md" or re.match(r"^results/u1_.*\.(json|npz)$", p)]
        if frozen:
            diff = _run(["git", "diff", "--name-only", "origin/main", "--", *frozen], check=True).stdout.strip()
            if diff:
                raise AssertionError(f"Frozen confirmatory artifacts modified vs origin/main:\n{diff}")
            print(f"  [OK] PREREG_UNIFIED_V1.md and {len(frozen) - 1} origin/main results/u1_* artifacts are untouched.")
    else:
        print("  [WARN] origin/main not found; skipped git diff check.")

    # Verify all vendored predecessor JSONs against SHA256SUMS.txt
    carried = ROOT / "results" / "carried_predecessors"
    sums_path = carried / "SHA256SUMS.txt"
    assert sums_path.exists(), f"Missing {sums_path}"
    entries = [line.strip().split(None, 1) for line in sums_path.read_text().splitlines() if line.strip()]
    assert len(entries) >= 20, f"Unexpectedly few vendored entries: {len(entries)}"
    for expected_hex, rel in entries:
        fpath = carried / rel.strip()
        assert fpath.exists(), f"Missing vendored file: {fpath}"
        actual_hex = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel}: {actual_hex} != {expected_hex}"
    print(f"  [OK] All {len(entries)} vendored predecessor JSONs match SHA256SUMS.txt verbatim.")


def gate_2_pytest_suite() -> None:
    print("\n=== Gate 2: Core Math, Kernel Parity, In-Place Decode & Panorama Symmetry (pytest) ===")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], cwd=ROOT, env=env, text=True, capture_output=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(f"pytest failed ({dt:.1f}s):\n{proc.stdout}\n{proc.stderr}")
    summary_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    print(f"  [OK] {summary_line} ({dt:.1f}s)")


def gate_3_manuscript_and_blind(skip_pdf: bool = False) -> None:
    print("\n=== Gate 3: Standalone Figures, Citation Bijection & Double-Blind Hygiene ===")
    gen_py = (ROOT / "paper" / "generate_figures.py").read_text()
    assert "ROOT.parent" not in gen_py and "../gauge-" not in gen_py, (
        "paper/generate_figures.py must not reference external sibling repo paths!"
    )
    print("  [OK] paper/generate_figures.py has zero external sibling-repo path reads.")

    tex = (ROOT / "paper" / "main.tex").read_text()
    bbl = (ROOT / "paper" / "main.bbl").read_text()
    assert "\\anonymousfalse" in tex, "paper/main.tex must default to \\anonymousfalse"

    # Extract all \cite{...} keys in main.tex (excluding commented lines)
    uncommented = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())
    cited: set[str] = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*(?:\[[^\]]*\])*\{([^}]+)\}", uncommented):
        for key in grp.split(","):
            k = key.strip()
            if k:
                cited.add(k)
    bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl))
    missing = cited - bbl_keys
    extra = bbl_keys - cited
    assert not missing and not extra, f"main.tex <-> main.bbl mismatch! missing={missing}, extra={extra}"
    print(f"  [OK] paper/main.tex <-> paper/main.bbl exact 1-to-1 bijection ({len(cited)} citations).")

    if skip_pdf:
        print("  [SKIP] Skipping tectonic double-blind PDF compile (--skip-pdf).")
        return

    tectonic = shutil.which("tectonic") or ("/opt/homebrew/bin/tectonic" if pathlib.Path("/opt/homebrew/bin/tectonic").exists() else None)
    pdftotext = shutil.which("pdftotext")
    if not tectonic or not pdftotext:
        print("  [WARN] tectonic or pdftotext not found; skipping live double-blind PDF build.")
        return

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        pdir = ROOT / "paper"
        shutil.copy(pdir / "main.tex", td / "main.tex")
        shutil.copy(pdir / "references.bib", td / "references.bib")
        shutil.copy(pdir / "tmlr.sty", td / "tmlr.sty")
        shutil.copy(pdir / "tmlr.bst", td / "tmlr.bst")
        shutil.copytree(pdir / "figures", td / "figures")
        (td / "main.tex").write_text(tex.replace("\\anonymousfalse", "\\anonymoustrue", 1))
        res = _run([tectonic, "--keep-intermediates", "--keep-logs", "main.tex"], cwd=td, check=False)
        if res.returncode != 0:
            raise AssertionError(f"Anonymous tectonic build failed:\n{res.stdout}\n{res.stderr}")
        log_txt = (td / "main.log").read_text(errors="ignore")
        bad_log = [ln for ln in log_txt.splitlines() if re.search(r"Overfull|Undefined|Multiply", ln)]
        assert not bad_log, "Overfull/Undefined warnings in anonymous build:\n" + "\n".join(bad_log[:10])
        anon_bbl = (td / "main.bbl").read_text()
        anon_pdf_txt = _run([pdftotext, str(td / "main.pdf"), "-"], cwd=td).stdout
        pat = r"(Peter\s+Wei|peterwei|metanoetes|huggingface\.co)"
        leaks_bbl = re.findall(pat, anon_bbl, re.I)
        leaks_pdf = re.findall(pat, anon_pdf_txt, re.I)
        assert not leaks_bbl and not leaks_pdf, f"Double-blind leaks! bbl={leaks_bbl}, pdf={leaks_pdf}"
    print("  [OK] \\anonymoustrue tectonic build passed with 0 Overfull/Undefined and 0 author/repo leaks.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-pdf", action="store_true", help="Skip live tectonic double-blind PDF check")
    args = parser.parse_args()
    t0 = time.perf_counter()
    gate_1_frozen_and_sha256()
    gate_2_pytest_suite()
    gate_3_manuscript_and_blind(skip_pdf=args.skip_pdf)
    print(f"\nALL 3 VERIFICATION GATES PASSED in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
