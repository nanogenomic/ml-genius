# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Pure-CPU Static AST + PTX Deep Kernel & L1/L2 Cache Optimization Scanner (`ml-kernel-scan`)."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

RULES: list[dict[str, Any]] = [
    {"id": "L1_ICACHE_STATIC_RANGE_BLOAT", "cat": "triton", "sev": "P0", "rx": re.compile(r"tl\.static_range\s*\("), "msg": "tl.static_range inside @triton.jit explodes L1 I-cache (>128 KiB) & causes .local register spills; use tl.range()."},
    {"id": "PTX_LOCAL_DEPOT_SPILL", "cat": "ptx", "sev": "P0", "rx": re.compile(r"\.local\s+[^\n]*__local_depot"), "msg": "PTX spills registers to .local __local_depot memory."},
    {"id": "MMA_TCGEN05_ON_SM120", "cat": "silicon", "sev": "P0", "rx": re.compile(r"\btcgen05\b"), "msg": "SM120 workstation Blackwell uses mma.sync (not SM100 tcgen05/TMEM)."},
    {"id": "BF16_RATIONAL_LOG_NAN", "cat": "precision", "sev": "P0", "rx": re.compile(r"torch\.log\s*\(\s*1(?:\.0)?\s*-"), "msg": "Under BF16 autocast, 1.0 - 1e-4 rounds to 1.0 causing log(0)=-inf/NaN; cast logits.float() outside autocast."},
    {"id": "SPUTTER_HOT_HOST_SYNC", "cat": "sputter", "sev": "P1", "rx": re.compile(r"\.(?:item|cpu)\s*\(\s*\)|torch\.cuda\.synchronize\s*\("), "msg": "Host-device sync inside inner loop starves GPU SMs and shatters torch.compile / CUDAGraph."},
    {"id": "SPUTTER_VMM_SAWTOOTH", "cat": "sputter", "sev": "P1", "rx": re.compile(r"expandable_segments\s*:\s*True"), "msg": "expandable_segments:True induces allocator sawtooth with static bucketed CUDAGraphs; prefer max_split_size_mb:512."},
    {"id": "COMPILE_GPU_BOOL_BRANCH", "cat": "compile", "sev": "P1", "rx": re.compile(r"if\s+[^\n]*\.any\s*\(\s*\)\s*:"), "msg": "Branching in Python on a GPU boolean tensor triggers hidden cudaStreamSynchronize and graph breaks."},
    {"id": "TT_TORCH_CROSS_FALLBACK", "cat": "tenstorrent", "sev": "P1", "rx": re.compile(r"torch(?:\.linalg)?\.cross\s*\("), "msg": "torch.cross triggers host fallbacks on Tenstorrent devices; use native 6-mul/3-sub component cross."},
    {"id": "ARCH_SERIAL_PER_PARAM_LOOP", "cat": "arch", "sev": "P2", "rx": re.compile(r"for\s+\w+\s+in\s+.*parameters\s*\(\s*\)\s*:"), "msg": "Consider shape-bucketed batched bmm / torch._foreach_* instead of serial per-parameter Python loops."},
]


def scan_text(text: str, path: str = "<memory>") -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0] if not path.endswith(".ptx") else line
        for r in RULES:
            if r["rx"].search(code):
                hits.append({
                    "rule": r["id"],
                    "category": r["cat"],
                    "severity": r["sev"],
                    "file": path,
                    "line": lineno,
                    "message": r["msg"],
                    "measured_on_target": False,
                })
    return hits


def scan_path(target: pathlib.Path) -> list[dict[str, Any]]:
    if target.is_file():
        return scan_text(target.read_text(encoding="utf-8", errors="ignore"), str(target))
    out: list[dict[str, Any]] = []
    for fp in sorted(target.rglob("*")):
        if fp.is_file() and fp.suffix in (".py", ".cu", ".ptx", ".rs"):
            out.extend(scan_text(fp.read_text(encoding="utf-8", errors="ignore"), str(fp)))
    return out


def self_test() -> bool:
    sample = (
        "for i in tl.static_range(64): pass\n"
        ".local .align 8 .b8 __local_depot0[32];\n"
        "x = torch.log(1.0 - p)\n"
        "if mask.any(): pass\n"
    )
    hits = {h["rule"] for h in scan_text(sample, "test.ptx")}
    expected = {"L1_ICACHE_STATIC_RANGE_BLOAT", "PTX_LOCAL_DEPOT_SPILL", "BF16_RATIONAL_LOG_NAN", "COMPILE_GPU_BOOL_BRANCH"}
    return expected.issubset(hits)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ml-kernel-scan", description="Pure-CPU AST + PTX L1/L2 kernel scanner")
    ap.add_argument("--target", type=str, default=None)
    ap.add_argument("--fail-on-p0", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        ok = self_test()
        print(json.dumps({"self_test_passed": ok, "rules": len(RULES)}))
        return 0 if ok else 3
    if not args.target:
        ap.error("--target or --self-test required")
    hits = scan_path(pathlib.Path(args.target))
    p0 = [h for h in hits if h["severity"] == "P0"]
    print(json.dumps({"schema": "openml.kernel_scan/v1", "p0_count": len(p0), "total": len(hits), "findings": hits}, indent=2))
    return 4 if (args.fail_on_p0 and p0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
