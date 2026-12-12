"""Entity-Scene-State Dependency Parser (deterministic + optional Gemini VLM mode)."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from bridgeshot.schemas import CausalEdge, EntitySpec, EntityType, ScriptSpec, ShotSpec


SHOT_SIZE_QUALITY_PRIOR: Dict[str, Dict[EntityType, float]] = {
    "close_up": {EntityType.CHARACTER: 0.94, EntityType.OBJECT: 0.88, EntityType.LOCATION: 0.28},
    "medium": {EntityType.CHARACTER: 0.80, EntityType.OBJECT: 0.78, EntityType.LOCATION: 0.62},
    "wide": {EntityType.CHARACTER: 0.42, EntityType.OBJECT: 0.40, EntityType.LOCATION: 0.92},
    "establishing": {EntityType.CHARACTER: 0.25, EntityType.OBJECT: 0.22, EntityType.LOCATION: 0.95},
    "occluded": {EntityType.CHARACTER: 0.30, EntityType.OBJECT: 0.32, EntityType.LOCATION: 0.45},
}


class EntityStateParser:
    """Parses scripts into an entity-shot incidence graph, reference quality priors,
    and intra-scene causal state edges.
    """

    def __init__(self, use_vlm: bool = False, model_name: str = "gemini-3.5-flash-lite") -> None:
        self.use_vlm = use_vlm
        self.model_name = model_name
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client()
        return self._client

    def estimate_q_src(self, shot: ShotSpec, entity: EntitySpec) -> float:
        """Predict expected reference quality q_src(s_i, e) from shot framing & occlusion."""
        if entity.entity_id in shot.q_src_overrides:
            return float(shot.q_src_overrides[entity.entity_id])
        base = SHOT_SIZE_QUALITY_PRIOR.get(shot.shot_size, SHOT_SIZE_QUALITY_PRIOR["medium"]).get(
            entity.entity_type, 0.5
        )
        if shot.is_occluded or shot.is_ambiguous_prior:
            base *= 0.48
        # Crowd / multi-entity dilution for foreground subjects
        fg_count = sum(1 for eid in shot.entities if not eid.startswith("loc_"))
        if entity.entity_type != EntityType.LOCATION and fg_count > 2:
            base *= max(0.65, 1.0 - 0.1 * (fg_count - 2))
        return round(min(1.0, max(0.05, base)), 4)

    def build_incidence_and_qualities(
        self, script: ScriptSpec
    ) -> Tuple[Dict[str, List[int]], Dict[Tuple[int, str], float]]:
        """Return entity -> [shot_ids] incidence map and (shot_id, entity_id) -> q_src."""
        incidence: Dict[str, List[int]] = {eid: [] for eid in script.entities}
        qualities: Dict[Tuple[int, str], float] = {}
        for shot in script.shots:
            for eid in shot.entities:
                if eid in script.entities:
                    incidence[eid].append(shot.shot_id)
                    qualities[(shot.shot_id, eid)] = self.estimate_q_src(shot, script.entities[eid])
        return incidence, qualities

    def infer_causal_edges(self, script: ScriptSpec) -> List[CausalEdge]:
        """Return explicit causal edges or infer intra-scene sequential state links."""
        if script.causal_edges:
            return list(script.causal_edges)
        edges: List[CausalEdge] = []
        for idx in range(len(script.shots) - 1):
            s_prev = script.shots[idx]
            s_next = script.shots[idx + 1]
            if s_prev.location_id == s_next.location_id:
                shared = [e for e in s_prev.entities if e in s_next.entities and not e.startswith("loc_")]
                for eid in shared:
                    edges.append(
                        CausalEdge(
                            src_shot=s_prev.shot_id,
                            dst_shot=s_next.shot_id,
                            entity_id=eid,
                            relation="continuous_action",
                            strength=0.9,
                        )
                    )
        return edges

    def extract_layered_prompt(self, script: ScriptSpec, shot: ShotSpec) -> str:
        """GroundShot-style layered prompt preventing premature entity leakage."""
        style_part = f"Global style: {script.global_caption}."
        ent_descs = []
        for eid in shot.entities:
            ent = script.entities.get(eid)
            if ent is not None:
                ent_descs.append(f"[{ent.name}: {ent.description}]")
        entity_part = "Active entities: " + "; ".join(ent_descs) + "."
        state_part = ""
        if shot.intended_open_state or shot.intended_end_state:
            state_part = f" State boundary: open='{shot.intended_open_state}', end='{shot.intended_end_state}'."
        return f"{style_part} {entity_part} Shot ({shot.shot_size}, {shot.camera_heading:.0f}deg): {shot.prompt}{state_part}"

    def parse_raw_script_vlm(self, raw_shots: List[str], global_caption: str = "") -> Dict:
        """Live Gemini Interactions API structured JSON script parser (entities, coreference, causal edges)."""
        client = self._get_client()
        numbered = "\n".join(f"Shot {i}: {text}" for i, text in enumerate(raw_shots))
        prompt = (
            "Parse the multi-shot video script into recurring entities (resolve pronouns/aliases to stable IDs), "
            "shot entity memberships, best expected reference shot per entity, and intra-scene causal state transitions.\n"
            f"Global Caption: {global_caption}\nScript:\n{numbered}"
        )
        schema = {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "entity_id": {"type": "string"},
                            "entity_type": {"type": "string"},
                            "description": {"type": "string"},
                            "best_reference_shot": {"type": "integer"},
                        },
                        "required": ["entity_id", "entity_type", "description", "best_reference_shot"],
                    },
                },
                "shots": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "shot_id": {"type": "integer"},
                            "entities": {"type": "array", "items": {"type": "string"}},
                            "shot_size": {"type": "string"},
                        },
                        "required": ["shot_id", "entities", "shot_size"],
                    },
                },
                "causal_transitions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "from_shot": {"type": "integer"},
                            "to_shot": {"type": "integer"},
                            "entity_id": {"type": "string"},
                        },
                        "required": ["from_shot", "to_shot", "entity_id"],
                    },
                },
            },
            "required": ["entities", "shots", "causal_transitions"],
        }
        interaction = client.interactions.create(
            model=self.model_name,
            input=prompt,
            response_format={"type": "text", "mime_type": "application/json", "schema": schema},
        )
        text = interaction.output_text or "{}"
        # Strip accidental markdown fences if any
        text = re.sub(r"^```json\s*|\s*```$", "", text.strip())
        return json.loads(text)
