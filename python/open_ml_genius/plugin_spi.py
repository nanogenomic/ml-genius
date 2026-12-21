# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Domain Rule-Pack SPI for Open `/ml-genius` and Anti-Rattle.

Allows external or private domain-specific teams (robotics, finance, biotech,
compilers, vision) to register custom AST rules, Lean 4 theorem roots, feature
entropy floors, and required evaluation metrics cleanly out-of-tree without
modifying or leaking private IP into the public open-source repositories.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any


@dataclasses.dataclass
class AstRuleSpec:
    rule_id: str
    severity: str  # "P0" | "P1" | "P2"
    pattern: str
    message: str


@dataclasses.dataclass
class DomainRulePack:
    pack_id: str
    version: str = "1.0.0"
    formal_theorems_root: str | None = None
    ast_rules: list[AstRuleSpec] = dataclasses.field(default_factory=list)
    entropy_floors: dict[str, float] = dataclasses.field(default_factory=dict)
    required_eval_metrics: list[str] = dataclasses.field(default_factory=list)

    @classmethod
    def from_json_file(cls, path: str | pathlib.Path) -> "DomainRulePack":
        raw: dict[str, Any] = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        rules = [
            AstRuleSpec(
                rule_id=str(r["rule_id"]),
                severity=str(r.get("severity", "P1")),
                pattern=str(r["pattern"]),
                message=str(r.get("message", "")),
            )
            for r in raw.get("ast_rules", [])
        ]
        return cls(
            pack_id=str(raw["pack_id"]),
            version=str(raw.get("version", "1.0.0")),
            formal_theorems_root=raw.get("formal_theorems_root"),
            ast_rules=rules,
            entropy_floors={str(k): float(v) for k, v in raw.get("entropy_floors", {}).items()},
            required_eval_metrics=[str(m) for m in raw.get("required_eval_metrics", [])],
        )


def load_domain_packs(pack_paths: list[str | pathlib.Path] | None = None) -> list[DomainRulePack]:
    """Load zero or more JSON domain packs cleanly; core ships with zero private packs."""
    packs: list[DomainRulePack] = []
    for p in pack_paths or []:
        fp = pathlib.Path(p)
        if fp.is_file():
            packs.append(DomainRulePack.from_json_file(fp))
    return packs
