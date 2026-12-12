"""Core typed data structures for BridgeShot."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class EntityType(str, Enum):
    CHARACTER = "character"
    OBJECT = "object"
    LOCATION = "location"


class ShotMode(str, Enum):
    ANCHOR = "anchor"
    CAUSAL_FORWARD = "causal_forward"
    BIDIRECTIONAL_BRIDGE = "bidirectional_bridge"


class ActionType(str, Enum):
    MOVE_FORWARD = "MOVE_FORWARD"
    ROTATE_LEFT = "ROTATE_LEFT"
    ROTATE_RIGHT = "ROTATE_RIGHT"
    ROTATE_BEHIND = "ROTATE_BEHIND"
    LOOK_UP = "LOOK_UP"
    LOOK_DOWN = "LOOK_DOWN"
    ZOOM = "ZOOM"
    CAPTURE_ANCHOR = "CAPTURE_ANCHOR"


ENTITY_PRIORITY: Dict[EntityType, int] = {
    EntityType.CHARACTER: 3,
    EntityType.OBJECT: 2,
    EntityType.LOCATION: 1,
}


@dataclass
class EntitySpec:
    entity_id: str
    name: str
    entity_type: EntityType
    description: str
    aliases: List[str] = field(default_factory=list)
    cultural_region: str = "neutral"

    @property
    def priority(self) -> int:
        return ENTITY_PRIORITY[self.entity_type]


@dataclass
class ShotSpec:
    shot_id: int  # 0-based narrative index
    prompt: str
    entities: List[str]  # ordered entity_ids present in this shot
    location_id: str
    shot_size: str = "medium"  # close_up | medium | wide | establishing | occluded
    camera_heading: float = 0.0  # degrees [0, 360)
    expected_counts: Dict[str, int] = field(default_factory=dict)
    intended_open_state: str = ""
    intended_end_state: str = ""
    is_ambiguous_prior: bool = False
    is_occluded: bool = False
    difficulty_level: int = 1  # 1, 2, 3
    q_src_overrides: Dict[str, float] = field(default_factory=dict)


@dataclass
class CausalEdge:
    src_shot: int
    dst_shot: int
    entity_id: str
    relation: str = "continuous_action"  # continuous_action | state_carryover | scene_revisit
    strength: float = 1.0


@dataclass
class ScriptSpec:
    script_id: str
    axis: str  # A | B | C | D | E
    submodule: str
    locale_tier: str  # developed | developing
    region: str  # UN M49 subregion
    global_caption: str
    entities: Dict[str, EntitySpec]
    shots: List[ShotSpec]
    causal_edges: List[CausalEdge] = field(default_factory=list)
    has_deceptive_prior: bool = False


@dataclass
class ScheduledShot:
    shot_id: int
    exec_step: int
    mode: ShotMode
    anchor_entities: List[str]
    prev_narrative_shot: Optional[int] = None
    next_narrative_shot: Optional[int] = None
    requires_two_sided_bridge: bool = False


@dataclass
class AnchorCandidate:
    candidate_id: str
    entity_id: str
    shot_id: int
    quality: float
    face_conf: float
    frontality: float
    embedding: List[float]
    attributes: Dict[str, str] = field(default_factory=dict)
    is_reconstructed_bg: bool = False
    has_residual_artifact: bool = False


@dataclass
class BeliefEntry:
    entity_id: str
    canonical: Optional[AnchorCandidate] = None
    provisional_pool: List[AnchorCandidate] = field(default_factory=list)
    auxiliaries: List[AnchorCandidate] = field(default_factory=list)
    support_count: int = 0
    contradiction_count: int = 0
    canonical_upgrades: int = 0
    confidence: float = 0.0
    falsification_triggered: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class NavStepLog:
    step: int
    action: str
    node_id: Tuple[int, int]
    heading: int
    observed_cues: List[str]
    info_gain: float
    valid_tool: bool = True
