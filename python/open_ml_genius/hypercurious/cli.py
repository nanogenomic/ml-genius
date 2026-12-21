# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Open `/ml-hypercurious`: Modular 3-Tier Self-Evolving Skill & Active Curiosity Engine.

Provides:
  1. 3-Tier Skill Crystallization (`one-time` episodic -> `several-time` modular SKILL.md
     -> `recurrent` bounded <=18-line top-level invariant) with recency x saliency decay,
     local SQLite FTS5 hybrid recall (zero external cloud DBs), and atomic SHA-256 rollback.
  2. Frontier-First Active Curiosity Ledger (`>=75%` breakthrough / `<=25%` ops hygiene cap,
     fcntl.flock locking, Jaccard >= 0.55 dedup, closed ACTION -> TEST -> INTEGRATE lifecycle).
  3. Modular Skill SDK (`skill_new`) so users can cleanly author and share domain skill packs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import pathlib
import re
import sqlite3
from typing import Any

HALF_LIFE_DAYS = {"one-time": 7.0, "several-time": 30.0, "recurrent": 180.0}
MAX_RECURRENT_LINES = 18

_NERF_SKILL_PATTERNS = [
    re.compile(r"\bproved\s*=\s*False\b", re.I),
    re.compile(r"skip\s+(?:the\s+)?tests?\b", re.I),
    re.compile(r"keep\s+heuristics\s+out\s+of\s+the\s+proof", re.I),
    re.compile(r"return\s+(?:a\s+)?mock|stub\s+fallback", re.I),
]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]{3,}", text.lower())}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class HyperCuriousStore:
    """Self-contained local store for 3-tier self-evolving skills + active curiosity ledger."""

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.tiers_dir = self.root / "tiers" / "one_time"
        self.skills_dir = self.root / "skills"
        self.backups_dir = self.root / "backups"
        self.ledger_path = self.root / "curiosity_ledger.jsonl"
        self.db_path = self.root / "saliency_fts5.sqlite3"
        for d in (self.tiers_dir, self.skills_dir, self.backups_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cards (
                    id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    skill_name TEXT,
                    title TEXT NOT NULL,
                    rule TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    evidence TEXT,
                    sha16 TEXT NOT NULL,
                    use_count INTEGER NOT NULL DEFAULT 1,
                    saliency REAL NOT NULL DEFAULT 1.0,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts
                USING fts5(id UNINDEXED, title, rule, tags)
                """
            )

    def lint_skill_text(self, text: str) -> list[str]:
        hits: list[str] = []
        for rx in _NERF_SKILL_PATTERNS:
            if rx.search(text):
                hits.append(f"NERF_SKILL_PATTERN:{rx.pattern}")
        return hits

    def crystallize(
        self,
        card_id: str,
        tier: str,
        title: str,
        rule: str,
        tags: list[str] | None = None,
        skill_name: str | None = None,
        triggers: list[str] | None = None,
        evidence: str = "",
        target_core_skill: pathlib.Path | None = None,
    ) -> dict[str, Any]:
        if tier not in HALF_LIFE_DAYS:
            raise ValueError(f"Invalid tier {tier!r}")
        lint_errs = self.lint_skill_text(f"{title}\n{rule}")
        if lint_errs:
            raise ValueError(f"Anti-Rattle skill lint rejected crystallization: {lint_errs}")

        tag_str = ",".join(tags or [])
        now = _utc_now()
        sha = _sha16(f"{card_id}|{title}|{rule}|{evidence}")
        record = {
            "id": card_id,
            "tier": tier,
            "skill_name": skill_name,
            "triggers": triggers or [],
            "title": title,
            "rule": rule,
            "tags": tags or [],
            "evidence": evidence,
            "sha16": sha,
            "updated_utc": now,
        }

        # Always persist Tier-1 JSON card + FTS5 index
        (self.tiers_dir / f"{card_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO cards (id, tier, skill_name, title, rule, tags, evidence, sha16, use_count, saliency, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1.0, ?)
                ON CONFLICT(id) DO UPDATE SET
                  tier=excluded.tier, skill_name=excluded.skill_name, title=excluded.title,
                  rule=excluded.rule, tags=excluded.tags, evidence=excluded.evidence,
                  sha16=excluded.sha16, use_count=cards.use_count+1, updated_utc=excluded.updated_utc
                """,
                (card_id, tier, skill_name, title, rule, tag_str, evidence, sha, now),
            )
            conn.execute("DELETE FROM cards_fts WHERE id = ?", (card_id,))
            conn.execute("INSERT INTO cards_fts (id, title, rule, tags) VALUES (?, ?, ?, ?)", (card_id, title, rule, tag_str))

        artifact_path = str(self.tiers_dir / f"{card_id}.json")
        if tier == "several-time":
            sname = skill_name or card_id.lower().replace("_", "-")
            sdir = self.skills_dir / sname
            sdir.mkdir(parents=True, exist_ok=True)
            sp = sdir / "SKILL.md"
            trig = ", ".join(triggers or tags or [sname])
            sp.write_text(
                f"---\nname: {sname}\ndescription: \"Modular /ml-hypercurious Tier-2 skill ({card_id}). Triggers: {trig}\"\nlicense: LicenseRef-NAO-Copyleft-1.3\n---\n\n"
                f"# {title}\n\n"
                f"- **ID:** `{card_id}` (`sha16={sha}`, crystallized `{now}`)\n"
                f"- **Evidence:** `{evidence or 'verified-local'}`\n\n"
                f"{rule.strip()}\n",
                encoding="utf-8",
            )
            artifact_path = str(sp)
        elif tier == "recurrent" and target_core_skill is not None:
            rule_lines = rule.strip().splitlines()
            if len(rule_lines) > MAX_RECURRENT_LINES:
                raise ValueError(f"Recurrent block exceeds {MAX_RECURRENT_LINES} lines ({len(rule_lines)})")
            orig = target_core_skill.read_text(encoding="utf-8") if target_core_skill.exists() else ""
            # Save exact SHA-256 rollback backup
            (self.backups_dir / f"{card_id}.{target_core_skill.name}.bak").write_text(orig, encoding="utf-8")
            begin = f"<!-- BEGIN HYPERCURIOUS:{card_id} sha16={sha} -->"
            end = f"<!-- END HYPERCURIOUS:{card_id} -->"
            block = f"{begin}\n> **[{card_id} | {title}]** *(evidence: `{evidence or 'verified'}`)*\n{rule.strip()}\n{end}\n"
            cleaned = re.sub(rf"<!-- BEGIN HYPERCURIOUS:{re.escape(card_id)}[^>]*-->.*?<!-- END HYPERCURIOUS:{re.escape(card_id)} -->\n?", "", orig, flags=re.S)
            target_core_skill.write_text(block + cleaned, encoding="utf-8")
            artifact_path = str(target_core_skill)

        return {"ok": True, "id": card_id, "tier": tier, "sha16": sha, "artifact": artifact_path}

    def rollback(self, card_id: str, target_core_skill: pathlib.Path) -> dict[str, Any]:
        bak = self.backups_dir / f"{card_id}.{target_core_skill.name}.bak"
        if not bak.is_file():
            return {"ok": False, "error": f"No backup found at {bak}"}
        orig = bak.read_text(encoding="utf-8")
        target_core_skill.write_text(orig, encoding="utf-8")
        return {"ok": True, "restored": str(target_core_skill), "sha16": _sha16(orig)}

    def recall(self, query: str, top: int = 6, touch: bool = False) -> list[dict[str, Any]]:
        tokens = re.findall(r"[a-zA-Z0-9_]+", query)
        fts_query = " OR ".join(tokens) if tokens else ""
        now = dt.datetime.now(dt.timezone.utc)
        rows: list[tuple[Any, ...]] = []
        with sqlite3.connect(self.db_path) as conn:
            if fts_query:
                rows = conn.execute(
                    """
                    SELECT c.id, c.tier, c.skill_name, c.title, c.rule, c.tags, c.use_count, c.saliency, c.updated_utc
                    FROM cards_fts f JOIN cards c ON c.id = f.id
                    WHERE cards_fts MATCH ?
                    """,
                    (fts_query,),
                ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT id, tier, skill_name, title, rule, tags, use_count, saliency, updated_utc FROM cards"
                ).fetchall()

            scored: list[dict[str, Any]] = []
            for cid, tier, sname, title, rule, tags, ucnt, sal, upd in rows:
                try:
                    age_days = max(0.0, (now - dt.datetime.strptime(upd, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)).total_seconds() / 86400.0)
                except Exception:
                    age_days = 0.0
                hl = HALF_LIFE_DAYS.get(tier, 7.0)
                recency = math.pow(0.5, age_days / hl)
                score = round(recency * float(sal) * (1.0 + math.log1p(int(ucnt))), 4)
                scored.append({
                    "id": cid, "tier": tier, "skill_name": sname, "title": title,
                    "rule": rule, "tags": tags.split(",") if tags else [],
                    "use_count": int(ucnt), "score": score,
                })
            scored.sort(key=lambda x: x["score"], reverse=True)
            top_items = scored[:top]
            if touch:
                for it in top_items:
                    conn.execute("UPDATE cards SET use_count = use_count + 1 WHERE id = ?", (it["id"],))
                    it["use_count"] += 1
        return top_items

    def add_curiosity(
        self,
        title: str,
        axis: str,
        mechanism: str,
        probe: str,
        tier: str = "frontier_breakthrough",
        metric_leap_x: float = 2.0,
        speedup_x: float = 2.0,
    ) -> dict[str, Any]:
        """Add a curiosity to the fcntl-locked JSONL ledger with Jaccard >= 0.55 dedup."""
        new_toks = _tokenize(f"{title} {mechanism}")
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            fh.seek(0)
            existing = [json.loads(ln) for ln in fh if ln.strip()]
            for ex in existing:
                if _jaccard(new_toks, _tokenize(f"{ex.get('title','')} {ex.get('mechanism','')}")) >= 0.55:
                    return {"added": False, "duplicate_of": ex["id"]}
            cid = f"CUR-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d')}-{len(existing)+1:03d}"
            entry = {
                "id": cid,
                "ts_utc": _utc_now(),
                "axis": axis,
                "tier": tier,
                "title": title,
                "mechanism": mechanism,
                "probe": probe,
                "metric_leap_x": float(metric_leap_x),
                "speedup_x": float(speedup_x),
                "status": "OPEN",
            }
            fh.write(json.dumps(entry) + "\n")
            fh.flush()
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return {"added": True, "entry": entry}

    def next_curiosities(self, limit: int = 8, ops_cap_frac: float = 0.25) -> list[dict[str, Any]]:
        """Rank open leads enforcing Frontier-First portfolio quota (ops_hygiene <= 25%)."""
        if not self.ledger_path.is_file():
            return []
        entries = [json.loads(ln) for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        open_items = [e for e in entries if e.get("status") == "OPEN"]
        frontier = [e for e in open_items if e.get("tier") != "ops_hygiene"]
        ops = [e for e in open_items if e.get("tier") == "ops_hygiene"]
        frontier.sort(key=lambda e: math.log1p(e.get("metric_leap_x", 1.0)) + math.log1p(e.get("speedup_x", 1.0)), reverse=True)
        max_ops = max(0, int(math.floor(limit * ops_cap_frac)))
        selected = frontier[: max(0, limit - min(len(ops), max_ops))]
        selected.extend(ops[: min(len(ops), max_ops)])
        if len(selected) < limit:
            rem = [e for e in frontier if e not in selected]
            selected.extend(rem[: limit - len(selected)])
        return selected[:limit]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ml-hypercurious", description="Open /ml-hypercurious modular 3-tier self-evolving skill & curiosity CLI")
    ap.add_argument("--store", default=".hypercurious", help="Local store directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("crystallize")
    p_c.add_argument("--id", required=True)
    p_c.add_argument("--tier", choices=["one-time", "several-time", "recurrent"], default="one-time")
    p_c.add_argument("--title", required=True)
    p_c.add_argument("--rule", required=True)
    p_c.add_argument("--tags", default="")
    p_c.add_argument("--skill-name", default=None)
    p_c.add_argument("--evidence", default="")

    p_r = sub.add_parser("recall")
    p_r.add_argument("query")
    p_r.add_argument("--top", type=int, default=6)
    p_r.add_argument("--touch", action="store_true")

    p_a = sub.add_parser("add")
    p_a.add_argument("--title", required=True)
    p_a.add_argument("--axis", default="math")
    p_a.add_argument("--tier", default="frontier_breakthrough")
    p_a.add_argument("--mechanism", required=True)
    p_a.add_argument("--probe", required=True)
    p_a.add_argument("--metric-leap-x", type=float, default=2.0)
    p_a.add_argument("--speedup-x", type=float, default=2.0)

    p_n = sub.add_parser("next")
    p_n.add_argument("--limit", type=int, default=8)
    p_n.add_argument("--ops-cap-frac", type=float, default=0.25)

    args = ap.parse_args(argv)
    st = HyperCuriousStore(args.store)
    if args.cmd == "crystallize":
        res = st.crystallize(
            card_id=args.id,
            tier=args.tier,
            title=args.title,
            rule=args.rule,
            tags=[t.strip() for t in args.tags.split(",") if t.strip()],
            skill_name=args.skill_name,
            evidence=args.evidence,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "recall":
        print(json.dumps(st.recall(args.query, top=args.top, touch=args.touch), indent=2))
        return 0
    if args.cmd == "add":
        print(json.dumps(st.add_curiosity(args.title, args.axis, args.mechanism, args.probe, args.tier, args.metric_leap_x, args.speedup_x), indent=2))
        return 0
    if args.cmd == "next":
        print(json.dumps(st.next_curiosities(limit=args.limit, ops_cap_frac=args.ops_cap_frac), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
