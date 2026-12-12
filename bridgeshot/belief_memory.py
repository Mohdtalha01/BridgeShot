"""Anti-Confirmation-Bias Belief Memory & Reversible Canonical Promotion."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from bridgeshot.schemas import AnchorCandidate, BeliefEntry


def cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-8
    return float(np.dot(va, vb) / denom)


class BeliefStateMemory:
    """Maintains per-entity canonical & provisional anchors with contradiction tracking
    and falsification probes to avoid GeoAgent/GroundShot early-anchor confirmation bias.
    """

    def __init__(
        self,
        tau_min: float = 0.40,
        tau_canon: float = 0.85,
        theta_id: float = 0.65,
        theta_div: float = 0.92,
        max_aux: int = 5,
        allow_provisional_upgrade: bool = True,
        contradiction_threshold: float = 0.55,
    ) -> None:
        self.tau_min = tau_min
        self.tau_canon = tau_canon
        self.theta_id = theta_id
        self.theta_div = theta_div
        self.max_aux = max_aux
        self.allow_provisional_upgrade = allow_provisional_upgrade
        self.contradiction_threshold = contradiction_threshold
        self.entries: Dict[str, BeliefEntry] = {}

    def get_or_create(self, entity_id: str) -> BeliefEntry:
        if entity_id not in self.entries:
            self.entries[entity_id] = BeliefEntry(entity_id=entity_id)
        return self.entries[entity_id]

    def register_candidate(
        self, candidate: AnchorCandidate, attr_match: float = 1.0
    ) -> Tuple[str, bool]:
        """Evaluate and admit an anchor candidate.

        Returns:
            (status_tag, trigger_falsification)
        """
        entry = self.get_or_create(candidate.entity_id)
        if candidate.quality < self.tau_min or candidate.has_residual_artifact:
            return "rejected_low_quality", False

        # No canonical anchor yet
        if entry.canonical is None:
            is_fg = not candidate.entity_id.startswith("loc_")
            canon_ready = candidate.quality >= self.tau_canon and (
                not is_fg or candidate.face_conf >= 0.70
            )
            if canon_ready:
                entry.canonical = candidate
                entry.provisional_pool.append(candidate)
                entry.support_count += 1
                entry.confidence = min(1.0, candidate.quality * attr_match)
                return "initialized_canonical", False
            return "rejected_not_canonical_ready", False

        # Canonical already exists: check consistency vs. contradiction
        sim_to_canon = cosine_sim(candidate.embedding, entry.canonical.embedding)
        if sim_to_canon < self.contradiction_threshold or attr_match < 0.6:
            entry.contradiction_count += 1
            entry.notes.append(
                f"shot={candidate.shot_id} contradicts canonical (sim={sim_to_canon:.2f}, attr={attr_match:.2f})"
            )
            # If provisional upgrade is enabled AND new candidate is strictly higher quality/attribute alignment
            # while previous canonical had weak support, allow a gated one-time upgrade (breaks confirmation bias!)
            if (
                self.allow_provisional_upgrade
                and entry.canonical_upgrades < 1
                and candidate.quality > entry.canonical.quality + 0.04
                and attr_match >= 0.85
                and entry.support_count <= 2
            ):
                entry.canonical = candidate
                entry.canonical_upgrades += 1
                entry.support_count += 1
                entry.confidence = min(1.0, candidate.quality * attr_match)
                entry.falsification_triggered = True
                return "upgraded_canonical_from_contradiction", True

            # Otherwise signal falsification if contradictions accumulate
            trigger = entry.contradiction_count >= 2 or attr_match < 0.5
            if trigger:
                entry.falsification_triggered = True
            return "contradiction_logged", trigger

        entry.support_count += 1
        entry.confidence = min(1.0, 0.7 * entry.confidence + 0.3 * sim_to_canon * attr_match)

        # Also check non-contradictory canonical upgrade if top-2 provisional buffer beats an imperfect initial anchor
        if (
            self.allow_provisional_upgrade
            and entry.canonical_upgrades < 1
            and candidate.quality >= entry.canonical.quality + 0.08
            and candidate.frontality >= entry.canonical.frontality
        ):
            entry.canonical = candidate
            entry.canonical_upgrades += 1
            return "upgraded_canonical_quality", False

        if sim_to_canon >= self.theta_id:
            all_refs = [entry.canonical] + entry.auxiliaries
            max_dup = max(cosine_sim(candidate.embedding, r.embedding) for r in all_refs)
            if max_dup <= self.theta_div:
                if len(entry.auxiliaries) < self.max_aux:
                    entry.auxiliaries.append(candidate)
                    return "added_auxiliary", False
                # Evict weakest auxiliary if new candidate is better
                weakest_idx = min(
                    range(len(entry.auxiliaries)), key=lambda i: entry.auxiliaries[i].quality
                )
                if candidate.quality > entry.auxiliaries[weakest_idx].quality:
                    entry.auxiliaries[weakest_idx] = candidate
                    return "replaced_auxiliary", False
            return "skipped_redundant", False
        return "rejected_inconsistent", False

    def retrieve(self, entity_id: str, max_k: int = 3) -> List[AnchorCandidate]:
        entry = self.entries.get(entity_id)
        if entry is None or entry.canonical is None:
            return []
        refs = [entry.canonical]
        aux_sorted = sorted(entry.auxiliaries, key=lambda a: a.quality, reverse=True)
        refs.extend(aux_sorted[: max(0, max_k - 1)])
        return refs

    def eviction_pass(self) -> int:
        removed = 0
        for entry in self.entries.values():
            kept = [a for a in entry.auxiliaries if a.quality >= 0.50]
            removed += len(entry.auxiliaries) - len(kept)
            entry.auxiliaries = kept
        return removed
