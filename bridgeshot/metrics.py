"""Unified Evaluation Metrics combining GroundBench (ARC, WCI, XCD, EAF, ESC),
MV Agent (TCS/CSC), and GeoAgent (Recovery, Invalid Tool Calls, Cultural Parity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _rescale01(sim: float) -> float:
    return float(np.clip((sim + 1.0) * 0.5, 0.0, 1.0))


@dataclass
class ShotOutputRecord:
    script_id: str
    shot_id: int
    locale_tier: str  # developed | developing
    entity_embeddings: Dict[str, np.ndarray]  # fg entity_id -> embedding
    entity_attr_scores: Dict[str, float]  # fg entity_id -> [0, 1]
    bg_embedding: np.ndarray
    bg_artifact_penalty: float
    open_state_vec: np.ndarray
    end_state_vec: np.ndarray
    script_faithfulness: float  # [0, 1]
    dynamic_degree: float  # [0, 1]
    valid_tool_calls: int
    total_tool_calls: int
    was_deceptive_prior: bool = False
    recovered_from_prior: bool = False
    nav_moves: int = 0
    nav_rotations: int = 0
    generations_used: int = 1


def compute_script_metrics(
    records: List[ShotOutputRecord],
    causal_pairs: List[Tuple[int, int]],
) -> Dict[str, float]:
    """Compute entity-grounded, spatial, causal-transition, and agentic metrics for a script."""
    by_shot = {r.shot_id: r for r in records}
    ordered_ids = sorted(by_shot.keys())

    # Collect appearances per entity
    appearances: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    attr_vals: List[float] = []
    for sid in ordered_ids:
        rec = by_shot[sid]
        for eid, emb in rec.entity_embeddings.items():
            appearances.setdefault(eid, []).append((sid, emb))
        attr_vals.extend(rec.entity_attr_scores.values())

    arc_scores: List[float] = []
    wci_scores: List[float] = []
    same_ent_sims: List[float] = []
    diff_ent_sims: List[float] = []

    for eid, apps in appearances.items():
        if len(apps) < 2:
            continue
        anchor_emb = apps[0][1]
        later_sims = [_rescale01(_cos(anchor_emb, emb)) for _, emb in apps[1:]]
        arc_scores.append(float(np.mean(later_sims)))
        wci_scores.append(float(np.min(later_sims)))
        for i in range(len(apps)):
            for j in range(i + 1, len(apps)):
                same_ent_sims.append(_rescale01(_cos(apps[i][1], apps[j][1])))

    # Cross-character discrimination (XCD): same-entity minus different-entity similarity
    entity_ids = sorted(appearances.keys())
    for i in range(len(entity_ids)):
        for j in range(i + 1, len(entity_ids)):
            e1, e2 = entity_ids[i], entity_ids[j]
            pair_sims = [
                _rescale01(_cos(a1, a2))
                for _, a1 in appearances[e1]
                for _, a2 in appearances[e2]
            ]
            if pair_sims:
                diff_ent_sims.append(float(np.mean(pair_sims)))

    arc = float(np.mean(arc_scores)) if arc_scores else 0.0
    wci = float(np.mean(wci_scores)) if wci_scores else 0.0
    if same_ent_sims and diff_ent_sims:
        xcd = float(np.mean(same_ent_sims) - np.mean(diff_ent_sims))
    else:
        xcd = 0.0
    eaf = float(np.mean(attr_vals)) if attr_vals else 0.0

    # ESC (background scene consistency across shots sharing scene, minus artifact penalty)
    bg_sims: List[float] = []
    for i in range(len(ordered_ids)):
        for j in range(i + 1, len(ordered_ids)):
            ri, rj = by_shot[ordered_ids[i]], by_shot[ordered_ids[j]]
            pen = 0.5 * (ri.bg_artifact_penalty + rj.bg_artifact_penalty)
            bg_sims.append(max(0.0, _rescale01(_cos(ri.bg_embedding, rj.bg_embedding)) - pen))
    esc = float(np.mean(bg_sims)) if bg_sims else 0.0

    # TCS: Transition Continuity Score across intra-scene causal pairs
    tcs_vals: List[float] = []
    for src, dst in causal_pairs:
        if src in by_shot and dst in by_shot:
            tcs_vals.append(_rescale01(_cos(by_shot[src].end_state_vec, by_shot[dst].open_state_vec)))
    if not tcs_vals and len(ordered_ids) >= 2:
        for k in range(len(ordered_ids) - 1):
            ri, rj = by_shot[ordered_ids[k]], by_shot[ordered_ids[k + 1]]
            tcs_vals.append(_rescale01(_cos(ri.end_state_vec, rj.open_state_vec)))
    tcs = float(np.mean(tcs_vals)) if tcs_vals else 0.0

    # Holistic ViCLIP-like proxy (CSC): mean pairwise composite similarity (entity avg + bg)
    csc_vals: List[float] = []
    for i in range(len(ordered_ids)):
        for j in range(i + 1, len(ordered_ids)):
            ri, rj = by_shot[ordered_ids[i]], by_shot[ordered_ids[j]]
            c_i = np.mean([ri.bg_embedding] + list(ri.entity_embeddings.values()), axis=0)
            c_j = np.mean([rj.bg_embedding] + list(rj.entity_embeddings.values()), axis=0)
            csc_vals.append(_rescale01(_cos(c_i, c_j)))
    csc = float(np.mean(csc_vals)) if csc_vals else 0.0

    nf = float(np.mean([r.script_faithfulness for r in records])) if records else 0.0
    dyn = float(np.mean([r.dynamic_degree for r in records])) if records else 0.0

    tot_tools = sum(r.total_tool_calls for r in records)
    val_tools = sum(r.valid_tool_calls for r in records)
    invalid_tool_pct = 100.0 * (1.0 - val_tools / max(1, tot_tools))

    deceptive = [r for r in records if r.was_deceptive_prior]
    recovery_rate = (
        100.0 * sum(1 for r in deceptive if r.recovered_from_prior) / len(deceptive)
        if deceptive
        else 100.0
    )

    total_moves = sum(r.nav_moves for r in records)
    total_rots = sum(r.nav_rotations for r in records)
    move_ratio = total_moves / max(1, total_moves + total_rots)

    return {
        "ARC": round(arc, 4),
        "WCI": round(wci, 4),
        "XCD": round(xcd, 4),
        "EAF": round(eaf, 4),
        "ESC": round(esc, 4),
        "TCS": round(tcs, 4),
        "CSC": round(csc, 4),
        "NF": round(nf, 4),
        "Dyn": round(dyn, 4),
        "InvalidToolPct": round(invalid_tool_pct, 2),
        "RecoveryRatePct": round(recovery_rate, 2),
        "MoveRatio": round(move_ratio, 4),
        "GenPerShot": round(float(np.mean([r.generations_used for r in records])), 3),
    }


def compute_cultural_parity_gap(per_script_metrics: List[Tuple[str, Dict[str, float]]]) -> Dict[str, float]:
    """Compute Developed minus Developing delta (GeoAgent-style parity metric; closer to 0 is fairer)."""
    dev = [m for tier, m in per_script_metrics if tier == "developed"]
    devg = [m for tier, m in per_script_metrics if tier == "developing"]
    if not dev or not devg:
        return {"ParityGap_ARC": 0.0, "ParityGap_EAF": 0.0, "ParityGap_ESC": 0.0}
    return {
        "ParityGap_ARC": round(float(np.mean([m["ARC"] for m in dev]) - np.mean([m["ARC"] for m in devg])), 4),
        "ParityGap_EAF": round(float(np.mean([m["EAF"] for m in dev]) - np.mean([m["EAF"] for m in devg])), 4),
        "ParityGap_ESC": round(float(np.mean([m["ESC"] for m in dev]) - np.mean([m["ESC"] for m in devg])), 4),
    }
