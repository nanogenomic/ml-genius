---
name: ml-hypercurious
description: "Modular 3-tier self-evolving skill crystallization & Frontier-First active curiosity engine (Open /ml-hypercurious): lets users modularly build their own skillsets, learn across sessions with SQLite FTS5 recency x saliency recall, enforce SHA-256 rollback, and prioritize >=75% breakthrough leads."
license: LicenseRef-NAO-Copyleft-1.3
---
<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->

# Open `/ml-hypercurious` — Modular Self-Evolving Skills & Frontier Curiosity Engine

Keep core skills razor-sharp with zero context bloat while continuously compounding verified learnings:

- **Tier 1 (`one-time`):** Ephemeral JSON episodic card + local SQLite FTS5 recency×saliency index (`7d` half-life; `0` edits to `SKILL.md`).
- **Tier 2 (`several-time`):** Dedicated modular standalone skill (`.hypercurious/skills/<name>/SKILL.md`, `30d` half-life; auto-linted by Anti-Rattle).
- **Tier 3 (`recurrent`):** Bounded `<= 18`-line SHA-256-grounded invariant block injected at top-level into core skills (`180d` half-life; atomic `rollback` restores exact prior bytes).

## Commands
```bash
ml-hypercurious add --title "..." --axis efficiency --mechanism "..." --probe "..." --metric-leap-x 5 --speedup-x 10
ml-hypercurious next --limit 8 --ops-cap-frac 0.25
ml-hypercurious crystallize --id EVOLVE-L2-PIN --tier several-time --skill-name hw-l2-pinner --title "..." --rule "..." --evidence receipt.json
ml-hypercurious recall "l1 icache triton static_range" --top 6 --touch
```

## Non-Negotiables
- **Zero Passive Wishlists:** Every curiosity transitions through `OPEN -> PROBED -> EXECUTED+INTEGRATED | REFUTED` with a disk-verified receipt.
- **Anti-Rattle Skill Hygiene:** Never crystallize mock fallbacks, test skips, unverified speedups, or unchecked dev modes.
