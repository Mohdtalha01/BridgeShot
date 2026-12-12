"""Unit tests verifying core algorithmic invariants of BridgeShot."""

import numpy as np
import torch

from benchmarks.cultural_trans_bench import build_cultural_trans_bench
from benchmarks.visual_world_renderer import build_visual_navigation_episodes
from bridgeshot.belief_memory import BeliefStateMemory
from bridgeshot.bt_gdpo import BeamTrunkGDPOTrainer, CandidateRollout, decoupled_gdpo_advantages
from bridgeshot.metrics import ShotOutputRecord, compute_cultural_parity_gap, compute_script_metrics
from bridgeshot.parser import EntityStateParser
from bridgeshot.scheduler import BidirectionalScheduler
from bridgeshot.schemas import AnchorCandidate, ShotMode
from bridgeshot.spatial_explorer import ActiveSpatialExplorer, build_synthetic_scene_env


def test_benchmark_composition():
    scripts = build_cultural_trans_bench()
    assert len(scripts) == 45
    total_shots = sum(len(s.shots) for s in scripts)
    assert total_shots == 315
    axes = {s.axis for s in scripts}
    assert axes == {"A", "B", "C", "D", "E"}
    axis_e = [s for s in scripts if s.axis == "E"]
    assert sum(1 for s in axis_e if s.locale_tier == "developed") == 5
    assert sum(1 for s in axis_e if s.locale_tier == "developing") == 5


def test_visual_episodes_render():
    eps = build_visual_navigation_episodes()
    assert len(eps) == 8
    for ep in eps:
        assert len(ep.view_images) == 2 * 3 * 4
        png = ep.view_images[((0, 0), 0)]
        assert png.startswith(b"\x89PNG")


def test_bidirectional_scheduler_prioritizes_closeup_and_flags_bridge():
    scripts = build_cultural_trans_bench()
    # Pick Axis C script where Shot 2 is close_up, Shots 0 & 1 are wide/medium in same room
    s = [sc for sc in scripts if sc.axis == "C"][0]
    scheduler = BidirectionalScheduler()
    dag, _ = scheduler.build_dependency_dag(s)
    assert len(dag.nodes) == len(s.shots)
    plan = scheduler.schedule(s, narrative_only=False)
    exec_order = [p.shot_id for p in plan]
    # Close-up shot 2 should execute before wide shot 0 for protagonist
    assert exec_order.index(2) < exec_order.index(0)
    assert any(p.requires_two_sided_bridge or p.mode == ShotMode.BIDIRECTIONAL_BRIDGE for p in plan)


def test_active_spatial_explorer_beats_2d_inpaint_under_occlusion():
    rng = np.random.default_rng(7)
    explorer = ActiveSpatialExplorer(action_budget=5)
    active_quals = []
    inpaint_quals = []
    for i in range(15):
        env = build_synthetic_scene_env(f"loc_{i}", rng, occluded_spawn=True)
        n_act, logs = explorer.explore_active(env)
        n_inp, _ = explorer.explore_2d_inpaint(env, rng)
        assert all(l.valid_tool for l in logs)
        active_quals.append(n_act.quality_score - 0.5 * n_act.occlusion_score)
        inpaint_quals.append(n_inp.quality_score - 0.5 * n_inp.occlusion_score)
    assert np.mean(active_quals) > np.mean(inpaint_quals)


def test_belief_memory_breaks_confirmation_bias_via_upgrade():
    mem = BeliefStateMemory(allow_provisional_upgrade=True)
    bad_vec = [1.0, 0.0, 0.0, 0.0]
    good_vec = [0.0, 1.0, 0.0, 0.0]
    c_init = AnchorCandidate("c0", "char_1", 0, 0.86, 0.72, 0.80, bad_vec)
    status, _ = mem.register_candidate(c_init, attr_match=0.80)
    assert status == "initialized_canonical"

    c_better = AnchorCandidate("c1", "char_1", 2, 0.96, 0.95, 0.95, good_vec)
    status2, falsif = mem.register_candidate(c_better, attr_match=0.95)
    assert status2 == "upgraded_canonical_from_contradiction"
    assert falsif is True
    assert mem.entries["char_1"].canonical.candidate_id == "c1"


def test_decoupled_gdpo_handles_ties_and_trains_bt_gdpo():
    # Tied reward column should yield 0 advantage without NaN
    r_mat = np.array(
        [
            [1.0, 0.8, 0.5],
            [1.0, 0.4, 0.9],
            [1.0, 0.6, 0.2],
            [1.0, 0.2, 0.4],
        ]
    )
    adv = decoupled_gdpo_advantages(r_mat, {"fmt": 0.2, "ent": 0.5, "cont": 0.3}, ["fmt", "ent", "cont"])
    assert np.all(np.isfinite(adv))
    assert np.isclose(np.mean(adv), 0.0, atol=1e-6)

    trainer = BeamTrunkGDPOTrainer(seed=0)
    states = np.random.randn(16, 12).astype(np.float32)
    loss_sft = trainer.tool_sft_warmup(states, steps=15)
    assert np.isfinite(loss_sft)

    group = [
        CandidateRollout(states[0], (1, 2, 1, 0), -1.2, {"fmt": 1.0, "ent": 0.9, "attr": 0.8, "cont": 0.85, "sem": 0.8}, 0.85),
        CandidateRollout(states[0], (0, 0, 0, 1), -1.5, {"fmt": 0.0, "ent": 0.3, "attr": 0.4, "cont": 0.4, "sem": 0.5}, 0.40),
    ]
    out = trainer.update_from_group(group)
    assert np.isfinite(out["loss"])


def test_metrics_and_parity():
    vec = np.array([1.0, 0.0, 0.0, 0.0])
    r0 = ShotOutputRecord("s0", 0, "developed", {"c1": vec}, {"c1": 0.9}, vec, 0.0, vec, vec, 0.9, 0.8, 1, 1, True, True, 2, 1, 1)
    r1 = ShotOutputRecord("s0", 1, "developed", {"c1": vec}, {"c1": 0.9}, vec, 0.0, vec, vec, 0.9, 0.8, 1, 1, False, False, 1, 0, 1)
    m = compute_script_metrics([r0, r1], [(0, 1)])
    assert np.isclose(m["ARC"], 1.0)
    assert np.isclose(m["TCS"], 1.0)
    assert m["InvalidToolPct"] == 0.0
    gap = compute_cultural_parity_gap([("developed", m), ("developing", m)])
    assert gap["ParityGap_ARC"] == 0.0
