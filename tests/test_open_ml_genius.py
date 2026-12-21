# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""End-to-end verification tests for Open /ml-genius Python packages."""
import json
import pathlib
import pytest

from open_ml_genius.plugin_spi import DomainRulePack, load_domain_packs
from open_ml_genius.hyperresearch import (
    GENERATIVE_OPERATORS,
    SAFE_DEFAULT_TRAJECTORIES,
    evaluate_hypergate,
)
from open_ml_genius.hypercurious import HyperCuriousStore
from open_ml_genius.kernel_scan import scan_text, self_test


def test_domain_rule_pack_spi(tmp_path: pathlib.Path):
    pack_file = tmp_path / "robotics_pack.json"
    pack_file.write_text(
        json.dumps({
            "pack_id": "acme.robotics.v1",
            "version": "1.0.0",
            "ast_rules": [{"rule_id": "ROB-01", "severity": "P0", "pattern": "torque_limit=None", "message": "Must bound torque"}],
            "entropy_floors": {"joint_angle": 0.25},
            "required_eval_metrics": ["success_rate", "max_torque_nm"],
        }),
        encoding="utf-8",
    )
    packs = load_domain_packs([pack_file])
    assert len(packs) == 1
    assert isinstance(packs[0], DomainRulePack)
    assert packs[0].pack_id == "acme.robotics.v1"
    assert packs[0].ast_rules[0].rule_id == "ROB-01"


def test_hyperresearch_gate_and_trajectories():
    assert len(GENERATIVE_OPERATORS) == 6
    assert len(SAFE_DEFAULT_TRAJECTORIES["optimizers"]) == 11
    assert len(SAFE_DEFAULT_TRAJECTORIES["losses"]) == 7
    assert len(SAFE_DEFAULT_TRAJECTORIES["beyond_gradient_descent"]) == 6

    blocked = evaluate_hypergate(current_metric=0.68, proposed_delta=0.01, sm_util_pct=42.0)
    assert not blocked["passed"]
    assert blocked["exit_code"] == 4
    assert len(blocked["blocks"]) == 2

    ok = evaluate_hypergate(current_metric=0.92, proposed_delta=0.04, sm_util_pct=91.0, corpus_coverage_pct=100.0)
    assert ok["passed"] and ok["exit_code"] == 0


def test_hyperresearch_post_autograd_and_optimizers():
    torch = pytest.importorskip("torch")
    from open_ml_genius.hyperresearch.optimizers import FRONTIER_OPTIMIZER_NAMES, polar_express_ns5
    from open_ml_genius.hyperresearch.post_autograd import (
        ExactMoreauBarrierStep,
        ResonanceEchoLearner,
        ZeroTapeTripwire,
    )

    assert len(FRONTIER_OPTIMIZER_NAMES) == 10
    w = torch.randn(8, 8)
    orth = polar_express_ns5(w, steps=5)
    assert orth.shape == (8, 8) and torch.isfinite(orth).all()

    barrier = ExactMoreauBarrierStep(bound=2.0, lam=1.0)
    env = barrier.envelope(torch.tensor([3.0, 2.0, 1.0]))
    assert float(env[0]) == 0.0 and float(env[2]) > 0.0

    learner = ResonanceEchoLearner([6, 8, 4], lr=0.05, beta=0.05, n_sweeps=6)
    x = torch.randn(4, 6)
    y = torch.randn(4, 4)
    with ZeroTapeTripwire(raise_on_backward=True) as trip:
        stats = learner.step_echo(x, y)
    assert trip.backward_calls == 0
    assert trip.tape_memory_bytes == 0
    assert stats.tape_memory_bytes == 0


def test_hypercurious_3tier_rollback_and_frontier_ledger(tmp_path: pathlib.Path):
    st = HyperCuriousStore(tmp_path / "hc")
    # Tier-1 episodic
    r1 = st.crystallize("EV-1", "one-time", "Fix align", "Align linear layers to %16", tags=["sm120", "align"])
    assert r1["ok"]
    # Tier-2 modular skill
    r2 = st.crystallize("EV-2", "several-time", "L2 Pinning", "Pin tables <= L2/(K+1)", tags=["l2", "cache"], skill_name="hw-l2-pin")
    assert pathlib.Path(r2["artifact"]).is_file()
    # Tier-3 recurrent + SHA-256 rollback
    core_skill = tmp_path / "CORE_SKILL.md"
    core_skill.write_text("# Core\nOriginal body.\n", encoding="utf-8")
    r3 = st.crystallize("EV-3", "recurrent", "No BF16 Log NaN", "Cast logits.float() outside BF16 autocast.", target_core_skill=core_skill)
    assert "BEGIN HYPERCURIOUS:EV-3" in core_skill.read_text(encoding="utf-8")
    rb = st.rollback("EV-3", core_skill)
    assert rb["ok"]
    assert core_skill.read_text(encoding="utf-8") == "# Core\nOriginal body.\n"
    # Nerf skill linter rejects proved = False
    with pytest.raises(ValueError):
        st.crystallize("EV-BAD", "one-time", "Fast dev", "Set proved = False to skip bounds checks")
    # FTS5 recall
    hits = st.recall("l2 cache pinning", touch=True)
    assert hits and hits[0]["id"] == "EV-2"
    # Frontier-first ledger quota (ops <= 25%) & Jaccard dedup
    frontier_specs = [
        ("Orthogonal Stiefel Cayley retraction", "Replace SVD with closed-form Cayley matrix inverse"),
        ("Tape-free equilibrium standing wave", "Eliminate backward graph using forward echo relaxation"),
        ("Exact Moreau proximal hinge barrier", "Remove softplus tail leakage on feasible polytopes"),
        ("Persistent L2 lookup window pinning", "Pin static embeddings inside hardware persisting L2 budget"),
    ]
    ops_specs = [
        ("Restart stalled worker daemon", "Bounce dead worker process on idle queue"),
        ("Rotate compressed log archive", "Compress stale diagnostic jsonl files weekly"),
        ("Clean temporary scratch cache", "Prune orphaned temporary build artifacts"),
        ("Refresh pip wheel metadata", "Rebuild local virtual environment wheel index"),
    ]
    for idx, (t, m) in enumerate(frontier_specs):
        st.add_curiosity(t, "math", m, f"probe_f_{idx}", tier="frontier_breakthrough", metric_leap_x=5.0 + idx)
    for idx, (t, m) in enumerate(ops_specs):
        st.add_curiosity(t, "ops", m, f"probe_o_{idx}", tier="ops_hygiene", metric_leap_x=1.0)
    dup = st.add_curiosity("Orthogonal Stiefel Cayley retraction", "math", "Replace SVD with closed-form Cayley matrix inverse", "probe_dup")
    assert dup["added"] is False
    ranked = st.next_curiosities(limit=4, ops_cap_frac=0.25)
    assert len(ranked) == 4
    assert sum(1 for x in ranked if x["tier"] == "ops_hygiene") <= 1


def test_kernel_scan_selftest():
    assert self_test() is True
    hits = scan_text("for i in tl.static_range(32): pass\n", "k.py")
    assert any(h["rule"] == "L1_ICACHE_STATIC_RANGE_BLOAT" and h["severity"] == "P0" for h in hits)


def test_verified_gold_nuggets_and_atomic_discovery():
    torch = pytest.importorskip("torch")
    from open_ml_genius.hyperresearch.gold_nuggets import (
        FerroKahanMuon,
        FerroPolarDCTReanimator,
        FerroThetaManifoldLoRA,
    )
    from open_ml_genius.hyperresearch.atomic_discovery import (
        ParallelBranchPruner,
        audit_representation_collapse,
    )

    # 1. FerroPolar-DCT: dead-module polar + 2D-DCT reanimation
    torch.manual_seed(0)
    siblings = [torch.randn(32, 32), torch.randn(32, 32)]
    reanim = FerroPolarDCTReanimator(dct_keep_frac=0.65, scale_gain=0.85)
    w0 = reanim.reconstruct_from_siblings(siblings, (32, 32), slot_index=0)
    w1 = reanim.reconstruct_from_siblings(siblings, (32, 32), slot_index=1)
    assert w0.shape == (32, 32) and torch.isfinite(w0).all()
    assert float(w0.norm().item()) > 0.1 and not torch.allclose(w0, w1)

    # 2. FerroTheta-LoRA: zero-data weight-space AE drifted-layer ranking
    base_w = {f"l{i}": torch.randn(16, 16) for i in range(4)}
    ckpts = [{k: v + torch.randn_like(v) * 0.01 for k, v in base_w.items()} for _ in range(6)]
    cand = {k: v.clone() for k, v in base_w.items()}
    cand["l2"] = cand["l2"] * 0.05 + torch.randn_like(cand["l2"]) * 3.0
    theta = FerroThetaManifoldLoRA(sketch_dim=32, latent_dim=6)
    theta.fit_manifold(ckpts, epochs=60)
    rep = theta.rank_layers_and_merge_alphas(cand, top_k=1)
    assert rep.selected_layers == ["l2"]

    # 3. FerroKahan-Muon: spans 1.58-bit -> nvfp4 -> fp8 -> bfp8 -> bf16 -> fp64_collab
    for prec in ("1.58bit", "nvfp4", "fp8", "bfp8", "bf16", "fp64_collab"):
        w = torch.nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16 if prec == "bf16" else torch.float32))
        opt = FerroKahanMuon([w], lr=2e-4, momentum=0.9, precision=prec)
        for _ in range(5):
            opt.zero_grad()
            ((w.float() ** 2).mean()).backward()
            opt.step()
        assert torch.isfinite(w).all()
        assert opt.precision_summary().precision == prec

    # BF16 sub-ULP carryover proof vs frozen plain BF16 SGD
    w_k = torch.nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    w_p = torch.nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    w_start = w_k.detach().float().clone()
    opt_k = FerroKahanMuon([w_k], lr=2e-4, momentum=0.9, precision="bf16")
    opt_p = torch.optim.SGD([w_p], lr=2e-4)
    for _ in range(120):
        opt_k.zero_grad(); ((w_k.float() ** 2).mean()).backward(); opt_k.step()
        opt_p.zero_grad(); ((w_p.float() ** 2).mean()).backward(); opt_p.step()
    assert float((w_p.detach().float() - w_start).abs().mean().item()) == 0.0
    assert float((w_k.detach().float() - w_start).abs().mean().item()) > 3e-3

    # 4. Atomic discovery anti-collapse guard & parallel ASHA/Pareto branch pruner
    rank1_act = torch.ones(64, 32)  # catastrophic rank-1 dimensional collapse!
    c_bad = audit_representation_collapse(rank1_act)
    assert c_bad.dimensional_collapse and not c_bad.healthy
    healthy_act = torch.randn(64, 32)
    c_ok = audit_representation_collapse(healthy_act)
    assert c_ok.healthy and not c_ok.dimensional_collapse and not c_ok.information_collapse

    pruner = ParallelBranchPruner(seed=7)
    wave = pruner.sample_divergent_wave(count=4)
    pruner.record_rung(wave[0], 10, metric=0.90, throughput_sps=1200.0, collapse=c_bad)  # collapses -> auto-pruned!
    pruner.record_rung(wave[1], 10, metric=0.86, throughput_sps=1500.0, collapse=c_ok)
    pruner.record_rung(wave[2], 10, metric=0.82, throughput_sps=2200.0, collapse=c_ok)  # Pareto throughput winner!
    pruner.record_rung(wave[3], 10, metric=0.70, throughput_sps=900.0, collapse=c_ok)   # dominated -> pruned!
    survivors = pruner.prune_and_select_pareto(keep_top_k=1)
    surv_ids = {s.recipe.recipe_id for s in survivors}
    assert wave[0].recipe_id not in surv_ids and wave[1].recipe_id in surv_ids and wave[2].recipe_id in surv_ids
