"""Canonical-First DAG Scheduler with Two-Sided Bidirectional Bridge Detection."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx

from bridgeshot.parser import EntityStateParser
from bridgeshot.schemas import CausalEdge, EntityType, ScheduledShot, ScriptSpec, ShotMode


class BidirectionalScheduler:
    """Computes an anchor-first topological execution schedule while tagging intermediate
    causal shots with bidirectional boundary conditioning constraints [f_{t-1}, f_{t+1}^{init}].
    """

    def __init__(self, parser: Optional[EntityStateParser] = None) -> None:
        self.parser = parser or EntityStateParser()

    def build_dependency_dag(
        self, script: ScriptSpec
    ) -> Tuple[nx.DiGraph, Dict[str, int]]:
        """Build shot dependency graph and resolve cycles by entity priority & quality gain."""
        incidence, qualities = self.parser.build_incidence_and_qualities(script)
        g = nx.DiGraph()
        for shot in script.shots:
            g.add_node(shot.shot_id)

        source_shots: Dict[str, int] = {}
        candidate_edges: List[Tuple[int, int, Tuple[int, float, int]]] = []

        for eid, shot_ids in incidence.items():
            if len(shot_ids) < 2:
                if shot_ids:
                    source_shots[eid] = shot_ids[0]
                continue
            ent = script.entities[eid]
            best_sid = max(shot_ids, key=lambda sid: (qualities[(sid, eid)], -sid))
            source_shots[eid] = best_sid
            best_q = qualities[(best_sid, eid)]
            for target_sid in shot_ids:
                if target_sid == best_sid:
                    continue
                gain = max(0.0, best_q - qualities[(target_sid, eid)])
                # Lower penalty score = weaker edge (drop weaker edges first on cycle)
                # Priority: character(3) > object(2) > location(1), then quality gain, then narrative proximity
                score = (ent.priority, round(gain, 4), -abs(target_sid - best_sid))
                candidate_edges.append((best_sid, target_sid, score))

        # Sort strongest edges first and insert greedily, skipping edges that create a cycle
        candidate_edges.sort(key=lambda x: x[2], reverse=True)
        for u, v, score in candidate_edges:
            if u == v:
                continue
            if not g.has_edge(u, v):
                g.add_edge(u, v, weight=score[1], priority=score[0])
                if not nx.is_directed_acyclic_graph(g):
                    g.remove_edge(u, v)

        return g, source_shots

    def schedule(self, script: ScriptSpec, narrative_only: bool = False) -> List[ScheduledShot]:
        """Compute execution order and assign bidirectional bridge modes."""
        causal_edges = self.parser.infer_causal_edges(script)
        causal_pairs = {(e.src_shot, e.dst_shot) for e in causal_edges}

        if narrative_only:
            order = [s.shot_id for s in sorted(script.shots, key=lambda s: s.shot_id)]
            source_shots = {}
        else:
            dag, source_shots = self.build_dependency_dag(script)
            # Lexicographic topological sort prefers higher out-degree anchors, then earlier narrative IDs
            order = list(
                nx.lexicographical_topological_sort(
                    dag, key=lambda sid: (-dag.out_degree(sid), sid)
                )
            )

        generated_so_far = set()
        anchor_map: Dict[int, List[str]] = {s.shot_id: [] for s in script.shots}
        for eid, sid in source_shots.items():
            anchor_map[sid].append(eid)

        scheduled: List[ScheduledShot] = []
        for exec_step, sid in enumerate(order):
            prev_sid = sid - 1 if (sid - 1 in generated_so_far and (sid - 1, sid) in causal_pairs) else None
            next_sid = sid + 1 if (sid + 1 in generated_so_far and (sid, sid + 1) in causal_pairs) else None

            if prev_sid is not None and next_sid is not None:
                mode = ShotMode.BIDIRECTIONAL_BRIDGE
                two_sided = True
            elif prev_sid is not None:
                mode = ShotMode.CAUSAL_FORWARD
                two_sided = False
            elif next_sid is not None:
                # Future shot already exists and precedes in causal chain: target closing boundary
                mode = ShotMode.BIDIRECTIONAL_BRIDGE
                two_sided = True
            else:
                mode = ShotMode.ANCHOR
                two_sided = False

            scheduled.append(
                ScheduledShot(
                    shot_id=sid,
                    exec_step=exec_step,
                    mode=mode,
                    anchor_entities=anchor_map.get(sid, []),
                    prev_narrative_shot=prev_sid,
                    next_narrative_shot=next_sid,
                    requires_two_sided_bridge=two_sided,
                )
            )
            generated_so_far.add(sid)

        return scheduled
