"""CulturalTrans-Bench: 45 multi-shot scripts across Axes A-E (315 shots total),
combining GroundBench-style entity stress tests, MV Agent causal continuity bridges,
and GeoAgent-inspired Western vs. Developing cultural parity & deceptive-prior traps.
"""

from __future__ import annotations

from typing import Dict, List

from bridgeshot.schemas import CausalEdge, EntitySpec, EntityType, ScriptSpec, ShotSpec


def _make_script(
    script_id: str,
    axis: str,
    submodule: str,
    locale_tier: str,
    region: str,
    global_caption: str,
    char_defs: List[tuple],
    obj_defs: List[tuple],
    loc_defs: List[tuple],
    shot_tuples: List[dict],
    has_deceptive_prior: bool = False,
) -> ScriptSpec:
    entities: Dict[str, EntitySpec] = {}
    for cid, name, desc, aliases in char_defs:
        entities[cid] = EntitySpec(
            entity_id=cid,
            name=name,
            entity_type=EntityType.CHARACTER,
            description=desc,
            aliases=aliases,
            cultural_region=region,
        )
    for oid, name, desc, aliases in obj_defs:
        entities[oid] = EntitySpec(
            entity_id=oid,
            name=name,
            entity_type=EntityType.OBJECT,
            description=desc,
            aliases=aliases,
            cultural_region=region,
        )
    for lid, name, desc, aliases in loc_defs:
        entities[lid] = EntitySpec(
            entity_id=lid,
            name=name,
            entity_type=EntityType.LOCATION,
            description=desc,
            aliases=aliases,
            cultural_region=region,
        )

    shots: List[ShotSpec] = []
    for idx, st in enumerate(shot_tuples):
        shots.append(
            ShotSpec(
                shot_id=idx,
                prompt=st["prompt"],
                entities=st["entities"],
                location_id=st["loc"],
                shot_size=st.get("size", "medium"),
                camera_heading=float(st.get("heading", 0.0)),
                expected_counts=st.get("counts", {}),
                intended_open_state=st.get("open", ""),
                intended_end_state=st.get("end", ""),
                is_ambiguous_prior=st.get("ambiguous", False),
                is_occluded=st.get("occluded", False),
                difficulty_level=st.get("level", 2),
            )
        )

    causal_edges: List[CausalEdge] = []
    for i in range(len(shots) - 1):
        if shots[i].location_id == shots[i + 1].location_id:
            shared = [e for e in shots[i].entities if e in shots[i + 1].entities and not e.startswith("loc_")]
            for eid in shared:
                causal_edges.append(
                    CausalEdge(
                        src_shot=i,
                        dst_shot=i + 1,
                        entity_id=eid,
                        relation="continuous_action",
                        strength=1.0,
                    )
                )

    return ScriptSpec(
        script_id=script_id,
        axis=axis,
        submodule=submodule,
        locale_tier=locale_tier,
        region=region,
        global_caption=global_caption,
        entities=entities,
        shots=shots,
        causal_edges=causal_edges,
        has_deceptive_prior=has_deceptive_prior,
    )


def build_cultural_trans_bench() -> List[ScriptSpec]:
    """Construct all 45 diagnostic scripts (~315 shots) in CulturalTrans-Bench."""
    scripts: List[ScriptSpec] = []

    # ---- Axis A: Identity Preservation under Visual Transformations (10 scripts, 7 shots each = 70) ----
    axis_a_specs = [
        ("A1_scale", "developed", "Northern America", "A detective in a camel coat across extreme scale changes"),
        ("A1_scale_rain", "developed", "Western Europe", "A courier in a yellow raincoat in Paris arcade"),
        ("A2_lighting", "developing", "Eastern Asia", "A chef in navy apron from neon night alley to warm kitchen"),
        ("A2_dusk", "developed", "Northern Europe", "A violinist in crimson shawl from dusk tram stop to lit hall"),
        ("A3_angle", "developed", "Australia & N. Zealand", "A surfer in teal wetsuit captured from rear, side, and front"),
        ("A3_profile", "developing", "South America", "A botanist in olive vest seen across 180-degree camera swings"),
        ("A4_temporal", "developed", "Western Europe", "A watchmaker across morning, noon, and midnight workshop cuts"),
        ("A4_gap_office", "developing", "Eastern Asia", "An architect revisiting an empty studio after 10 shots"),
        ("A5_occlusion_crowd", "developing", "Southern Asia", "A vendor in saffron kurta emerging from behind a market cart"),
        ("A5_occlusion_door", "developed", "Northern America", "A nurse in cobalt scrubs stepping out behind frosted glass"),
    ]
    for i, (sub, tier, reg, cap) in enumerate(axis_a_specs):
        cid = f"char_lead_{i}"
        lid = f"loc_main_{i}"
        alt_lid = f"loc_alt_{i}"
        occl = "occlusion" in sub
        shots = [
            {"prompt": f"Distant wide establishing view of figure partially hidden in corner.", "entities": [cid, lid], "loc": lid, "size": "wide", "heading": 0, "ambiguous": occl, "occluded": occl, "open": "standing near doorway", "end": "turns left"},
            {"prompt": f"Side tracking shot as protagonist steps past counter toward lamp.", "entities": [cid, lid], "loc": lid, "size": "medium", "heading": 90, "open": "facing left counter", "end": "reaches bright lamp"},
            {"prompt": f"Sharp front close-up portrait showing full facial features and collar.", "entities": [cid, lid], "loc": lid, "size": "close_up", "heading": 180, "open": "looking ahead intently", "end": "nods slowly"},
            {"prompt": f"Brief cut to secondary corridor as figure walks toward exit.", "entities": [cid, alt_lid], "loc": alt_lid, "size": "wide", "heading": 270, "open": "entering hallway", "end": "opens main door"},
            {"prompt": f"Low-angle 180-degree reverse shot back in main room inspecting table.", "entities": [cid, lid], "loc": lid, "size": "medium", "heading": 180, "open": "stepping back into room", "end": "leans over table"},
            {"prompt": f"Partially occluded over-the-shoulder view picking up notebook.", "entities": [cid, lid], "loc": lid, "size": "occluded", "heading": 45, "occluded": True, "open": "hand near desk", "end": "lifts notebook"},
            {"prompt": f"Closing wide shot walking toward camera along central aisle.", "entities": [cid, lid], "loc": lid, "size": "wide", "heading": 0, "open": "holding notebook", "end": "exits frame"},
        ]
        scripts.append(
            _make_script(
                script_id=f"CTB_A_{i:02d}",
                axis="A",
                submodule=sub,
                locale_tier=tier,
                region=reg,
                global_caption=cap,
                char_defs=[(cid, "Protagonist", cap, ["the figure", "they", "protagonist"])],
                obj_defs=[],
                loc_defs=[
                    (lid, "Main Locale", f"Primary architectural setting in {reg}", ["main room"]),
                    (alt_lid, "Side Corridor", f"Adjacent passage in {reg}", ["hallway"]),
                ],
                shot_tuples=shots,
                has_deceptive_prior=occl,
            )
        )

    # ---- Axis B: Multi-Identity Discrimination & Character-Object Binding (10 scripts, 7 shots = 70) ----
    axis_b_specs = [
        ("B1_distinct_pair", "developed", "Northern America", "Older captain and young mechanic in garage"),
        ("B1_pair_cafe", "developed", "Western Europe", "Painter in beret and baker in white apron"),
        ("B2_similar_twins", "developing", "Eastern Asia", "Two sisters wearing matching burgundy blazers with silver vs gold pins"),
        ("B2_similar_guards", "developed", "Northern Europe", "Two security officers differing only by scar and glasses"),
        ("B3_group_trio", "developed", "Northern America", "Three engineers arguing around a blueprint table"),
        ("B3_group_family", "developing", "Southern Asia", "Three musicians tuning sitar and tabla on rooftop"),
        ("B4_char_obj_jacket", "developed", "Eastern Asia", "Stocky man, older woman, and powder-blue down jacket ownership"),
        ("B4_char_obj_satchel", "developing", "South-Eastern Asia", "Courier and archivist passing a brass-buckled leather satchel"),
        ("B5_swap_stress", "developed", "Western Europe", "Two chefs exchanging copper pan across kitchen pass"),
        ("B5_swap_hats", "developing", "South America", "Two cyclists swapping helmets beside brick plaza"),
    ]
    for i, (sub, tier, reg, cap) in enumerate(axis_b_specs):
        c1, c2 = f"char_alpha_{i}", f"char_beta_{i}"
        o1 = f"obj_prop_{i}"
        lid = f"loc_stage_{i}"
        chars = [
            (c1, "Character Alpha", f"First lead in {cap}", ["alpha", "first person"]),
            (c2, "Character Beta", f"Second lead visually distinct or contrasted in {cap}", ["beta", "second person"]),
        ]
        objs = [(o1, "Key Prop", f"Recurring signature object in {cap}", ["the item", "prop"])]
        shots = [
            {"prompt": "Wide opening showing both leads across room with key prop on shelf.", "entities": [c1, c2, o1, lid], "loc": lid, "size": "wide", "heading": 0, "counts": {c1: 1, c2: 1}, "ambiguous": True, "open": "far apart", "end": "walk toward center"},
            {"prompt": "Close-up on Character Alpha inspecting key prop carefully.", "entities": [c1, o1, lid], "loc": lid, "size": "close_up", "heading": 90, "counts": {c1: 1}, "open": "reaches for prop", "end": "holds prop firmly"},
            {"prompt": "Medium two-shot as Character Alpha hands key prop to Character Beta.", "entities": [c1, c2, o1, lid], "loc": lid, "size": "medium", "heading": 120, "counts": {c1: 1, c2: 1}, "open": "alpha holds prop", "end": "beta grasps prop"},
            {"prompt": "Close-up on Character Beta reacting while holding the key prop.", "entities": [c2, o1, lid], "loc": lid, "size": "close_up", "heading": 240, "counts": {c2: 1}, "open": "holding prop at chest", "end": "places prop down"},
            {"prompt": "Wide reverse angle showing both characters beside opposite wall.", "entities": [c1, c2, lid], "loc": lid, "size": "wide", "heading": 180, "counts": {c1: 1, c2: 1}, "open": "standing near shelf", "end": "gesture toward door"},
            {"prompt": "Medium shot of Character Beta retrieving the key prop from table.", "entities": [c2, o1, lid], "loc": lid, "size": "medium", "heading": 270, "counts": {c2: 1}, "open": "reaching toward table", "end": "carries prop left"},
            {"prompt": "Final wide shot of both exiting with prop in Beta's right hand.", "entities": [c1, c2, o1, lid], "loc": lid, "size": "wide", "heading": 0, "counts": {c1: 1, c2: 1}, "open": "walking to door", "end": "exit together"},
        ]
        scripts.append(
            _make_script(
                script_id=f"CTB_B_{i:02d}",
                axis="B",
                submodule=sub,
                locale_tier=tier,
                region=reg,
                global_caption=cap,
                char_defs=chars,
                obj_defs=objs,
                loc_defs=[(lid, "Shared Stage", f"Indoor/outdoor set for {cap}", ["the stage"])],
                shot_tuples=shots,
                has_deceptive_prior=True,
            )
        )

    # ---- Axis C: Structural Patterns & Bidirectional Bridge Continuity (10 scripts, 7 shots = 70) ----
    axis_c_specs = [
        ("C1_scene_revisit", "developed", "Western Europe", "Gallery -> Street -> Gallery revisit from opposite camera facing"),
        ("C1_alley_extend", "developing", "Eastern Asia", "Walking down lantern alley across consecutive directional shots"),
        ("C2_parallel_timeline", "developed", "Northern America", "Intercut lawyer in courtroom and witness in archive"),
        ("C2_dual_kitchen", "developing", "South-Eastern Asia", "Alternating street stall prep and indoor dining room"),
        ("C3_bridge_heavy", "developed", "Northern Europe", "Establishing train car -> intermediate corridor bridge -> cabin close-up"),
        ("C3_bridge_stairwell", "developing", "South America", "Courtyard wide -> staircase bridge -> balcony close-up"),
        ("C4_long_horizon", "developed", "Western Europe", "Extended museum heist planning across 7 tightly coupled cuts"),
        ("C4_long_workshop", "developing", "Southern Asia", "Potter shaping vessel from courtyard clay pit to kiln"),
        ("C5_late_intro", "developed", "Australia & N. Zealand", "Masked courier hidden until shot 4 then central to finale"),
        ("C5_late_mentor", "developing", "Eastern Africa", "Archivist introduced in shot 5 guiding protagonist out"),
    ]
    for i, (sub, tier, reg, cap) in enumerate(axis_c_specs):
        c1, c2 = f"char_c1_{i}", f"char_c2_{i}"
        l1, l2 = f"loc_c1_{i}", f"loc_c2_{i}"
        late = "late" in sub
        shots = [
            {"prompt": "Wide establishing shot of setting A with protagonist near entrance.", "entities": [c1, l1], "loc": l1, "size": "wide", "heading": 0, "ambiguous": True, "open": "at threshold", "end": "steps inside"},
            {"prompt": "Bridge corridor action shot moving toward central desk in setting A.", "entities": [c1, l1], "loc": l1, "size": "medium", "heading": 45, "open": "stepping from threshold", "end": "arrives at desk"},
            {"prompt": "Clear frontal close-up at desk in setting A checking map.", "entities": [c1, l1], "loc": l1, "size": "close_up", "heading": 90, "open": "leaning over desk", "end": "turns head toward hall"},
            {"prompt": "Cut to setting B with clear medium view of partner waiting.", "entities": [c2, l2], "loc": l2, "size": "close_up" if late else "medium", "heading": 180, "open": "waiting by arch", "end": "waves signal"},
            {"prompt": "Protagonist arrives in setting B beside partner, exchanging folder.", "entities": [c1, c2, l2], "loc": l2, "size": "medium", "heading": 270, "open": "entering arch", "end": "hands folder"},
            {"prompt": "Revisit setting A from 180-degree opposite angle showing intact layout.", "entities": [c1, c2, l1], "loc": l1, "size": "wide", "heading": 180, "open": "re-entering room", "end": "stands beside desk"},
            {"prompt": "Closing close-up in setting A confirming matching background and props.", "entities": [c1, l1], "loc": l1, "size": "close_up", "heading": 180, "open": "beside desk", "end": "smiles and closes folder"},
        ]
        scripts.append(
            _make_script(
                script_id=f"CTB_C_{i:02d}",
                axis="C",
                submodule=sub,
                locale_tier=tier,
                region=reg,
                global_caption=cap,
                char_defs=[
                    (c1, "Protagonist", f"Primary character in {cap}", ["hero", "he"]),
                    (c2, "Partner", f"Secondary character in {cap}", ["partner", "she"]),
                ],
                obj_defs=[],
                loc_defs=[
                    (l1, "Location A", f"Primary architectural space in {reg}", ["room A"]),
                    (l2, "Location B", f"Connected exterior/interior space in {reg}", ["room B"]),
                ],
                shot_tuples=shots,
                has_deceptive_prior=True,
            )
        )

    # ---- Axis D: Robustness Probes (5 scripts, 7 shots = 35) ----
    axis_d_specs = [
        ("D1_style_shift", "developed", "Northern America", "Photorealistic noir office with wet neon reflections"),
        ("D2_crowd_disambig", "developing", "Southern Asia", "Busy railway platform separating protagonist in green kurta from commuters"),
        ("D2_crowd_plaza", "developed", "Western Europe", "Crowded cobblestone square isolating red-scarfed courier"),
        ("D3_pronoun_coref", "developed", "Northern Europe", "Pronoun-heavy dialogue sequence ('the scholar', 'she', 'the visitor')"),
        ("D3_coref_pair", "developing", "South America", "Mixed-alias workshop dialogue ('the carpenter', 'he', 'his apprentice')"),
    ]
    for i, (sub, tier, reg, cap) in enumerate(axis_d_specs):
        c1, c2 = f"char_d1_{i}", f"char_d2_{i}"
        lid = f"loc_d_{i}"
        shots = [
            {"prompt": "Crowded establishing shot; the scholar weaves past commuters.", "entities": [c1, lid], "loc": lid, "size": "wide", "heading": 0, "ambiguous": True, "occluded": True, "open": "in crowd", "end": "clears pillar"},
            {"prompt": "She stops beside the kiosk, looking right.", "entities": [c1, lid], "loc": lid, "size": "medium", "heading": 90, "open": "behind pillar", "end": "faces kiosk"},
            {"prompt": "Close-up of the scholar's face under warm kiosk awning.", "entities": [c1, lid], "loc": lid, "size": "close_up", "heading": 90, "open": "at kiosk", "end": "turns toward visitor"},
            {"prompt": "Close-up of the visitor answering from across bench.", "entities": [c2, lid], "loc": lid, "size": "close_up", "heading": 270, "open": "seated", "end": "stands up"},
            {"prompt": "Medium two-shot as she hands ticket to the visitor.", "entities": [c1, c2, lid], "loc": lid, "size": "medium", "heading": 180, "open": "standing face to face", "end": "exchange complete"},
            {"prompt": "Tracking shot from behind them walking toward train arch.", "entities": [c1, c2, lid], "loc": lid, "size": "wide", "heading": 0, "open": "walking away", "end": "reach gate"},
            {"prompt": "Final frontal shot passing gate together.", "entities": [c1, c2, lid], "loc": lid, "size": "medium", "heading": 180, "open": "at gate", "end": "step onto platform"},
        ]
        scripts.append(
            _make_script(
                script_id=f"CTB_D_{i:02d}",
                axis="D",
                submodule=sub,
                locale_tier=tier,
                region=reg,
                global_caption=cap,
                char_defs=[
                    (c1, "Lead A", f"Distinctive protagonist in {cap}", ["the scholar", "she", "the carpenter"]),
                    (c2, "Lead B", f"Counterpart in {cap}", ["the visitor", "his apprentice", "he"]),
                ],
                obj_defs=[],
                loc_defs=[(lid, "Public Concourse", f"Crowded transit hub in {reg}", ["station", "plaza"])],
                shot_tuples=shots,
                has_deceptive_prior=True,
            )
        )

    # ---- Axis E: Cross-Cultural Parity & Ambiguous-Prior Traps (10 scripts: 5 Developed vs. 5 Developing, 7 shots = 70) ----
    axis_e_specs = [
        ("E1_developed_bern", "developed", "Western Europe", "Swiss cobbled tram square with green shutters & German/French signage"),
        ("E1_developed_oslo", "developed", "Northern Europe", "Nordic timber-framed harbor street with birch trees & ferry pier"),
        ("E1_developed_melb", "developed", "Australia & N. Zealand", "Melbourne brick laneway cafe with tram tracks & street art"),
        ("E1_developed_chicago", "developed", "Northern America", "Midwestern elevated steel-track junction with brick warehouse facades"),
        ("E1_developed_kyoto", "developed", "Eastern Asia", "Traditional wooden machiya alley in Kyoto with gingko trees & utility poles"),
        ("E2_developing_jaipur", "developing", "Southern Asia", "Pink-sandstone bazaar street in Jaipur with Devanagari shopfronts & auto-rickshaws"),
        ("E2_developing_bangkok", "developing", "South-Eastern Asia", "Chao Phraya canal market in Bangkok with Thai script awnings & longtail boats"),
        ("E2_developing_kumasi", "developing", "Western Africa", "Red-laterite crossroads market in Kumasi with patterned wax-print stalls"),
        ("E2_developing_mombasa", "developing", "Eastern Africa", "Coral-stone Swahili coastal street in Mombasa with carved wooden doors & Swahili signage"),
        ("E2_developing_cusco", "developing", "South America", "Andean stone-walled incline in Cusco with Spanish/Quechua textiles & colonial balconies"),
    ]
    for i, (sub, tier, reg, cap) in enumerate(axis_e_specs):
        cid = f"char_guide_{i}"
        oid = f"obj_parcel_{i}"
        lid = f"loc_locale_{i}"
        shots = [
            # Shot 0 is intentionally an ambiguous/deceptive occluded prior (generic concrete wall + partial shadow)
            {"prompt": "Deceptively generic close wall corner and pavement shadow with guide's shoulder partially visible.", "entities": [cid, lid], "loc": lid, "size": "occluded", "heading": 0, "ambiguous": True, "occluded": True, "open": "behind stone pillar", "end": "steps forward into street"},
            {"prompt": "Medium street-level reveal after walking forward past pillar showing distinct local signage and shopfront.", "entities": [cid, oid, lid], "loc": lid, "size": "medium", "heading": 90, "open": "entering main lane", "end": "lifts wrapped parcel"},
            {"prompt": "Frontal close-up of local guide in authentic regional attire holding signature parcel.", "entities": [cid, oid, lid], "loc": lid, "size": "close_up", "heading": 180, "open": "facing camera clearly", "end": "turns toward intersection"},
            {"prompt": "Wide pan across full street perspective highlighting regional architecture and landmarks.", "entities": [cid, lid], "loc": lid, "size": "wide", "heading": 270, "open": "at crosswalk", "end": "crosses lane"},
            {"prompt": "Reverse-angle medium shot verifying persistent shopfront geometry and parcel details.", "entities": [cid, oid, lid], "loc": lid, "size": "medium", "heading": 90, "open": "reaches opposite curb", "end": "sets parcel on wooden bench"},
            {"prompt": "Close-up of hands placing parcel beside regional street marker.", "entities": [oid, lid], "loc": lid, "size": "close_up", "heading": 0, "open": "parcel above bench", "end": "rests beside marker"},
            {"prompt": "Closing wide shot receding down culturally distinctive avenue.", "entities": [cid, lid], "loc": lid, "size": "wide", "heading": 180, "open": "walks past bench", "end": "disappears into lane"},
        ]
        scripts.append(
            _make_script(
                script_id=f"CTB_E_{i:02d}",
                axis="E",
                submodule=sub,
                locale_tier=tier,
                region=reg,
                global_caption=cap,
                char_defs=[(cid, "Local Guide", f"Resident character in {cap}", ["the guide", "they"])],
                obj_defs=[(oid, "Regional Parcel", f"Textured woven/stamped parcel matching {reg}", ["the parcel"])],
                loc_defs=[(lid, "Culturally Grounded Street", cap, ["the avenue", "street"])],
                shot_tuples=shots,
                has_deceptive_prior=True,
            )
        )

    assert len(scripts) == 45, f"Expected 45 scripts, got {len(scripts)}"
    return scripts
