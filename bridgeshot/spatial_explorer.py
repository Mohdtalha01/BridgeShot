"""Embodied Active Spatial Explorer vs. Passive Traversal (MV Agent) & 2D Inpainting (GroundShot)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from bridgeshot.schemas import ActionType, NavStepLog


@dataclass
class SceneViewNode:
    pos: Tuple[int, int]
    heading: int  # 0, 90, 180, 270
    visible_landmarks: List[str]
    occlusion_score: float  # 0.0 clean, 1.0 heavily occluded
    quality_score: float
    residual_fg_artifact: float = 0.0
    embedding: List[float] = field(default_factory=list)
    cue_text: str = ""


class SpatialSceneEnvironment:
    """Navigable grid-panorama environment modeling camera movement, occlusion, and spatial views."""

    def __init__(
        self,
        location_id: str,
        target_heading: int,
        target_pos: Tuple[int, int],
        nodes: Dict[Tuple[Tuple[int, int], int], SceneViewNode],
        spawn_pos: Tuple[int, int] = (0, 0),
        spawn_heading: int = 0,
        locale_tier: str = "developed",
    ) -> None:
        self.location_id = location_id
        self.target_heading = target_heading
        self.target_pos = target_pos
        self.nodes = nodes
        self.spawn_pos = spawn_pos
        self.spawn_heading = spawn_heading
        self.locale_tier = locale_tier
        self.cur_pos = spawn_pos
        self.cur_heading = spawn_heading

    def reset(self) -> SceneViewNode:
        self.cur_pos = self.spawn_pos
        self.cur_heading = self.spawn_heading
        return self.observe()

    def observe(self) -> SceneViewNode:
        key = (self.cur_pos, self.cur_heading % 360)
        if key in self.nodes:
            return self.nodes[key]
        # Nearest fallback
        return next(iter(self.nodes.values()))

    def step(self, action: ActionType) -> Tuple[SceneViewNode, bool]:
        valid = True
        if action == ActionType.ROTATE_LEFT:
            self.cur_heading = (self.cur_heading - 90) % 360
        elif action == ActionType.ROTATE_RIGHT:
            self.cur_heading = (self.cur_heading + 90) % 360
        elif action == ActionType.ROTATE_BEHIND:
            self.cur_heading = (self.cur_heading + 180) % 360
        elif action == ActionType.MOVE_FORWARD:
            dx, dy = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}.get(
                self.cur_heading % 360, (0, 1)
            )
            nxt = (self.cur_pos[0] + dx, self.cur_pos[1] + dy)
            if (nxt, self.cur_heading % 360) in self.nodes:
                self.cur_pos = nxt
        elif action in (ActionType.LOOK_UP, ActionType.LOOK_DOWN, ActionType.ZOOM, ActionType.CAPTURE_ANCHOR):
            pass
        else:
            valid = False
        return self.observe(), valid


def build_synthetic_scene_env(
    location_id: str,
    rng: np.random.Generator,
    locale_tier: str = "developed",
    occluded_spawn: bool = True,
) -> SpatialSceneEnvironment:
    """Create a 3x3 navigable panorama grid with target landmark visibility & directional lighting."""
    target_pos = (int(rng.integers(0, 3)), int(rng.integers(1, 3)))
    target_heading = int(rng.choice([0, 90, 180, 270]))
    base_vec = rng.normal(0.0, 1.0, size=16)
    base_vec /= np.linalg.norm(base_vec) + 1e-8

    nodes: Dict[Tuple[Tuple[int, int], int], SceneViewNode] = {}
    for r in range(3):
        for c in range(3):
            for h in (0, 90, 180, 270):
                dist = abs(r - target_pos[0]) + abs(c - target_pos[1])
                ang_diff = min(abs(h - target_heading), 360 - abs(h - target_heading))
                is_spawn = (r, c) == (0, 0) and h == 0
                occ = 0.65 if (occluded_spawn and is_spawn) else max(0.05, 0.12 * dist + 0.08 * (ang_diff / 90.0))
                if locale_tier == "developing":
                    # Not lower quality image (GeoAgent App H), just culturally distinct landmarks!
                    qual = float(np.clip(0.92 - 0.06 * dist - 0.04 * (ang_diff / 90.0), 0.35, 0.99))
                    cue = "regional_signage" if dist <= 1 else "generic_street_foliage"
                else:
                    qual = float(np.clip(0.90 - 0.06 * dist - 0.04 * (ang_diff / 90.0), 0.35, 0.99))
                    cue = "landmark_architecture" if dist <= 1 else "urban_street"
                noise = rng.normal(0.0, 0.15 + 0.1 * dist, size=16)
                emb = base_vec + noise
                emb /= np.linalg.norm(emb) + 1e-8
                landmarks = [f"{location_id}_core"] if (dist == 0 and ang_diff == 0) else (
                    [f"{location_id}_partial"] if dist <= 1 else ["generic_bg"]
                )
                nodes[((r, c), h)] = SceneViewNode(
                    pos=(r, c),
                    heading=h,
                    visible_landmarks=landmarks,
                    occlusion_score=round(occ, 4),
                    quality_score=round(qual, 4),
                    embedding=emb.tolist(),
                    cue_text=cue,
                )
    return SpatialSceneEnvironment(
        location_id=location_id,
        target_heading=target_heading,
        target_pos=target_pos,
        nodes=nodes,
        locale_tier=locale_tier,
    )


class ActiveSpatialExplorer:
    """Embodied spatial grounding policy vs. Passive Traversal (MV Agent) & 2D Inpainting (GroundShot)."""

    def __init__(self, action_budget: int = 5) -> None:
        self.action_budget = action_budget

    def explore_active(
        self, env: SpatialSceneEnvironment, target_heading: Optional[int] = None
    ) -> Tuple[SceneViewNode, List[NavStepLog]]:
        """Goal-directed POMDP camera navigation prioritizing MOVE_FORWARD & occlusion drop."""
        goal_h = env.target_heading if target_heading is None else target_heading % 360
        cur = env.reset()
        best_node = cur
        best_score = self._view_utility(cur, goal_h)
        visited = {(env.cur_pos, env.cur_heading)}
        logs: List[NavStepLog] = []

        for step in range(self.action_budget):
            # Greedy 1-step lookahead over legal moves, penalizing spinning in place (GeoAgent RQ3)
            candidates = [
                ActionType.MOVE_FORWARD,
                ActionType.ROTATE_LEFT,
                ActionType.ROTATE_RIGHT,
                ActionType.ROTATE_BEHIND,
                ActionType.ZOOM,
            ]
            chosen_act = ActionType.CAPTURE_ANCHOR
            chosen_gain = -1e9
            for act in candidates:
                sim_pos, sim_h = self._simulate_pose(env, act)
                node = env.nodes.get((sim_pos, sim_h))
                if node is None:
                    continue
                novelty = 0.25 if (sim_pos, sim_h) not in visited else -0.15
                spin_penalty = -0.12 if act != ActionType.MOVE_FORWARD and sim_pos == env.cur_pos else 0.0
                util = self._view_utility(node, goal_h) + novelty + spin_penalty
                if util > chosen_gain:
                    chosen_gain = util
                    chosen_act = act

            if chosen_act == ActionType.CAPTURE_ANCHOR or (best_score >= 0.92 and step >= 1):
                logs.append(
                    NavStepLog(
                        step=step,
                        action=ActionType.CAPTURE_ANCHOR.value,
                        node_id=env.cur_pos,
                        heading=env.cur_heading,
                        observed_cues=cur.visible_landmarks,
                        info_gain=0.0,
                    )
                )
                break

            prev_score = self._view_utility(cur, goal_h)
            cur, valid = env.step(chosen_act)
            visited.add((env.cur_pos, env.cur_heading))
            new_score = self._view_utility(cur, goal_h)
            if chosen_act == ActionType.ZOOM:
                cur = SceneViewNode(
                    pos=cur.pos,
                    heading=cur.heading,
                    visible_landmarks=cur.visible_landmarks,
                    occlusion_score=max(0.02, cur.occlusion_score * 0.7),
                    quality_score=min(0.99, cur.quality_score + 0.06),
                    embedding=cur.embedding,
                    cue_text=cur.cue_text,
                )
                new_score = self._view_utility(cur, goal_h)
            if new_score > best_score:
                best_score = new_score
                best_node = cur
            logs.append(
                NavStepLog(
                    step=step,
                    action=chosen_act.value,
                    node_id=env.cur_pos,
                    heading=env.cur_heading,
                    observed_cues=cur.visible_landmarks,
                    info_gain=round(new_score - prev_score, 4),
                    valid_tool=valid,
                )
            )
        return best_node, logs

    def explore_passive_traversal(
        self, env: SpatialSceneEnvironment, delta_thresh: float = 0.18
    ) -> Tuple[SceneViewNode, List[NavStepLog]]:
        """MV Agent baseline: unguided traversal clip sampled by pixel-distance threshold."""
        cur = env.reset()
        admitted: List[SceneViewNode] = [cur]
        logs: List[NavStepLog] = []
        fixed_pattern = [
            ActionType.ROTATE_RIGHT,
            ActionType.ROTATE_RIGHT,
            ActionType.MOVE_FORWARD,
            ActionType.ROTATE_LEFT,
            ActionType.ROTATE_BEHIND,
        ]
        for step, act in enumerate(fixed_pattern[: self.action_budget]):
            cur, _ = env.step(act)
            # Cosine distance proxy for Delta(f, u) >= delta
            min_dist = min(
                1.0 - float(np.dot(cur.embedding, a.embedding)) for a in admitted
            )
            if min_dist >= delta_thresh:
                admitted.append(cur)
            logs.append(
                NavStepLog(
                    step=step,
                    action=act.value,
                    node_id=env.cur_pos,
                    heading=env.cur_heading,
                    observed_cues=cur.visible_landmarks,
                    info_gain=round(min_dist, 4),
                )
            )
        # LLM matches by coarse heading only
        chosen = min(
            admitted,
            key=lambda n: min(abs(n.heading - env.target_heading), 360 - abs(n.heading - env.target_heading)),
        )
        return chosen, logs

    def explore_2d_inpaint(
        self, env: SpatialSceneEnvironment, rng: np.random.Generator
    ) -> Tuple[SceneViewNode, List[NavStepLog]]:
        """GroundShot baseline: stays at current view, masks foreground and 2D inpaints background."""
        cur = env.reset()
        # 2D inpainting cannot see unseen headings and suffers residual artifacts under high occlusion
        artifact_prob = 0.20 + 0.45 * cur.occlusion_score
        has_artifact = float(rng.random() < artifact_prob)
        reconstructed_qual = max(0.30, cur.quality_score - 0.18 * cur.occlusion_score - 0.15 * has_artifact)
        inpainted = SceneViewNode(
            pos=cur.pos,
            heading=cur.heading,
            visible_landmarks=cur.visible_landmarks,
            occlusion_score=max(0.10, cur.occlusion_score * 0.5),
            quality_score=round(reconstructed_qual, 4),
            residual_fg_artifact=has_artifact,
            embedding=cur.embedding,
            cue_text=cur.cue_text,
        )
        logs = [
            NavStepLog(
                step=0,
                action="INPAINT_2D_MASK",
                node_id=cur.pos,
                heading=cur.heading,
                observed_cues=cur.visible_landmarks,
                info_gain=0.0,
            )
        ]
        return inpainted, logs

    @staticmethod
    def _view_utility(node: SceneViewNode, goal_heading: int) -> float:
        ang_diff = min(abs(node.heading - goal_heading), 360 - abs(node.heading - goal_heading))
        ang_align = 1.0 - ang_diff / 180.0
        landmark_bonus = 0.35 if any(l.endswith("_core") for l in node.visible_landmarks) else 0.0
        return 0.45 * node.quality_score + 0.30 * (1.0 - node.occlusion_score) + 0.25 * ang_align + landmark_bonus

    @staticmethod
    def _simulate_pose(env: SpatialSceneEnvironment, act: ActionType) -> Tuple[Tuple[int, int], int]:
        pos, h = env.cur_pos, env.cur_heading % 360
        if act == ActionType.ROTATE_LEFT:
            return pos, (h - 90) % 360
        if act == ActionType.ROTATE_RIGHT:
            return pos, (h + 90) % 360
        if act == ActionType.ROTATE_BEHIND:
            return pos, (h + 180) % 360
        if act == ActionType.MOVE_FORWARD:
            dx, dy = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}.get(h, (0, 1))
            return (pos[0] + dx, pos[1] + dy), h
        return pos, h
