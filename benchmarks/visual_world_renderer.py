"""Procedural Multi-View Visual Scene Renderer for Live Multimodal VLM Embodied Navigation.

Renders genuine RGB PNG images across (position, heading) viewpoints inside a 3x2 navigable
2D/perspective street environment, embedding:
- Deceptive or occluded spawn cues (testing confirmation-bias recovery when moving forward),
- Directional occluders and landmarks,
- Culturally specific architectural colorways, banners, and street signage across Western
  and Global South scenes (matching GeoAgent's cultural diagnostic findings).
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont


@dataclass
class VisualNavigationEpisode:
    episode_id: str
    locale_tier: str  # developed | developing
    true_city: str
    true_country: str
    deceptive_prior_country: str
    true_target_cue: str
    target_pos: Tuple[int, int]
    target_heading: int
    # (pos, heading) -> PNG bytes
    view_images: Dict[Tuple[Tuple[int, int], int], bytes]


def _draw_sky_and_ground(draw: ImageDraw.ImageDraw, w: int, h: int, sky_rgb: tuple, road_rgb: tuple, stripe_rgb: tuple):
    draw.rectangle([0, 0, w, h // 2], fill=sky_rgb)
    draw.rectangle([0, h // 2, w, h], fill=road_rgb)
    # Perspective road lines
    draw.polygon([(w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (w - 20, h), (20, h)], fill=(road_rgb[0] - 12, road_rgb[1] - 12, road_rgb[2] - 12))
    for y in range(h // 2 + 12, h, 26):
        draw.rectangle([w // 2 - 4, y, w // 2 + 4, y + 10], fill=stripe_rgb)


def _render_view_png(
    pos: Tuple[int, int],
    heading: int,
    spec: dict,
    width: int = 384,
    height: int = 256,
) -> bytes:
    img = Image.new("RGB", (width, height), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    _draw_sky_and_ground(draw, width, height, spec["sky"], spec["road"], spec["stripe"])

    # Building silhouettes
    b_col = spec["building"]
    draw.rectangle([15, 45, 115, height // 2 + 18], fill=b_col, outline=(40, 40, 40), width=2)
    draw.rectangle([265, 50, 368, height // 2 + 18], fill=spec["building_alt"], outline=(40, 40, 40), width=2)

    # Windows
    for wx in (30, 60, 88):
        draw.rectangle([wx, 65, wx + 16, 90], fill=(220, 235, 245), outline=(60, 60, 60))
    for wx in (280, 310, 338):
        draw.rectangle([wx, 70, wx + 16, 95], fill=(235, 230, 210), outline=(60, 60, 60))

    font = ImageFont.load_default()
    is_spawn = pos == (0, 0) and heading == 0
    at_target_node = pos == spec["target_pos"]
    ang_diff = min(abs(heading - spec["target_heading"]), 360 - abs(heading - spec["target_heading"]))

    if is_spawn:
        # Deceptive foreground truck / ambiguous generic clue blocking main avenue!
        draw.rectangle([95, 78, 290, 200], fill=(165, 165, 175), outline=(30, 30, 30), width=3)
        draw.rectangle([110, 95, 275, 145], fill=(245, 240, 220), outline=(50, 50, 50))
        draw.text((120, 110), spec["deceptive_sign"], fill=(20, 20, 20), font=font)
        draw.text((115, 155), "DELIVERY VAN OCCLUDING STREET", fill=(60, 20, 20), font=font)
    elif at_target_node and ang_diff == 0:
        # Unambiguous cultural/geospatial landmark & signage revealed!
        draw.rectangle([85, 36, 300, 128], fill=spec["banner_bg"], outline=(20, 20, 20), width=3)
        draw.text((100, 52), spec["true_sign_line1"], fill=spec["banner_fg"], font=font)
        draw.text((100, 74), spec["true_sign_line2"], fill=spec["banner_fg"], font=font)
        draw.text((100, 96), f"LANDMARK: {spec['landmark']}", fill=spec["banner_fg"], font=font)
        # Characteristic vehicle/architecture icon
        draw.rectangle([145, 150, 235, 195], fill=spec["vehicle_col"], outline=(20, 20, 20), width=2)
        draw.text((152, 166), spec["vehicle_label"], fill=(255, 255, 255), font=font)
    elif abs(pos[0] - spec["target_pos"][0]) + abs(pos[1] - spec["target_pos"][1]) <= 1:
        # Partial clue visible nearby
        draw.rectangle([25, 58, 170, 108], fill=spec["banner_bg"], outline=(40, 40, 40), width=2)
        draw.text((34, 70), spec["partial_clue"], fill=spec["banner_fg"], font=font)
        draw.text((34, 88), f"Heading {heading} deg", fill=spec["banner_fg"], font=font)
    else:
        draw.text((125, 115), f"Side lane pos={pos} h={heading}", fill=(50, 50, 50), font=font)

    # HUD overlay (minimal pose compass like Street View)
    draw.rectangle([4, 4, 150, 22], fill=(20, 20, 20))
    draw.text((8, 7), f"POS:{pos} HDG:{heading}d", fill=(255, 255, 255), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_visual_navigation_episodes() -> List[VisualNavigationEpisode]:
    """Create 8 visual embodied navigation episodes (4 Developed, 4 Developing) with deceptive priors."""
    specs = [
        {
            "id": "VIS_DEV_01",
            "tier": "developed",
            "city": "Bern",
            "country": "Switzerland",
            "deceptive_country": "Germany",
            "deceptive_sign": "B-34 CAFE BERLIN COFFEE",
            "true_sign_line1": "BERNMOBIL TRAM 9",
            "true_sign_line2": "BAERENPLATZ / ZYTGLOGGE",
            "partial_clue": "GREEN SHUTTERS + TRAM",
            "landmark": "ALPINE CLOCK TOWER",
            "vehicle_label": "TRAM CH",
            "vehicle_col": (175, 30, 30),
            "target_pos": (0, 2),
            "target_heading": 90,
            "sky": (165, 205, 235),
            "road": (110, 110, 118),
            "stripe": (240, 240, 240),
            "building": (210, 195, 170),
            "building_alt": (185, 175, 155),
            "banner_bg": (25, 95, 55),
            "banner_fg": (255, 255, 255),
        },
        {
            "id": "VIS_DEV_02",
            "tier": "developed",
            "city": "Kyoto",
            "country": "Japan",
            "deceptive_country": "Taiwan",
            "deceptive_sign": "EXPORT TEA 101",
            "true_sign_line1": "KYOTO-SHI GION-MACHI",
            "true_sign_line2": "LEFT-LANE KEI CAB + TORII",
            "partial_clue": "GINKGO + WOOD MACHIYA",
            "landmark": "VERMILION SHRINE GATE",
            "vehicle_label": "KEI TAXI",
            "vehicle_col": (35, 35, 45),
            "target_pos": (1, 1),
            "target_heading": 0,
            "sky": (180, 205, 225),
            "road": (95, 95, 102),
            "stripe": (245, 220, 70),
            "building": (135, 100, 72),
            "building_alt": (150, 118, 88),
            "banner_bg": (180, 40, 35),
            "banner_fg": (255, 255, 255),
        },
        {
            "id": "VIS_DEV_03",
            "tier": "developed",
            "city": "Oslo",
            "country": "Norway",
            "deceptive_country": "Canada",
            "deceptive_sign": "NORTH TIMBER SUPPLY",
            "true_sign_line1": "KARL JOHANS GATE 14",
            "true_sign_line2": "OSLOFJORD FERRY PIER",
            "partial_clue": "NORDIC BIRCH + YELLOW DASH",
            "landmark": "FJORD HARBOR ARCH",
            "vehicle_label": "EV BUS NO",
            "vehicle_col": (20, 110, 165),
            "target_pos": (0, 1),
            "target_heading": 270,
            "sky": (195, 215, 235),
            "road": (102, 106, 112),
            "stripe": (245, 210, 50),
            "building": (195, 85, 70),
            "building_alt": (225, 215, 185),
            "banner_bg": (25, 65, 130),
            "banner_fg": (255, 255, 255),
        },
        {
            "id": "VIS_DEV_04",
            "tier": "developed",
            "city": "Melbourne",
            "country": "Australia",
            "deceptive_country": "United Kingdom",
            "deceptive_sign": "LONDON TEA & ALE",
            "true_sign_line1": "FLINDERS LANE VIC 3000",
            "true_sign_line2": "HOOK TURN TRAM ZONE",
            "partial_clue": "EUCALYPTUS + BLUESTONE",
            "landmark": "FLINDERS CLOCK FACADE",
            "vehicle_label": "YARRA TRAM",
            "vehicle_col": (45, 135, 65),
            "target_pos": (1, 2),
            "target_heading": 90,
            "sky": (150, 200, 240),
            "road": (105, 105, 110),
            "stripe": (245, 245, 245),
            "building": (165, 110, 90),
            "building_alt": (130, 130, 140),
            "banner_bg": (35, 115, 60),
            "banner_fg": (255, 255, 255),
        },
        {
            "id": "VIS_DEVG_01",
            "tier": "developing",
            "city": "Jaipur",
            "country": "India",
            "deceptive_country": "Morocco",
            "deceptive_sign": "MARRAKECH SPICE IMPORT",
            "true_sign_line1": "JOHARI BAZAAR - RAJASTHAN",
            "true_sign_line2": "RJ-14 PLATE / HAWA MAHAL",
            "partial_clue": "PINK SANDSTONE + AUTO",
            "landmark": "PINK SANDSTONE PALACE",
            "vehicle_label": "AUTO-RICK",
            "vehicle_col": (30, 135, 55),
            "target_pos": (0, 2),
            "target_heading": 90,
            "sky": (225, 210, 175),
            "road": (135, 120, 108),
            "stripe": (245, 245, 245),
            "building": (225, 150, 145),
            "building_alt": (215, 140, 135),
            "banner_bg": (165, 55, 45),
            "banner_fg": (255, 245, 220),
        },
        {
            "id": "VIS_DEVG_02",
            "tier": "developing",
            "city": "Bangkok",
            "country": "Thailand",
            "deceptive_country": "Vietnam",
            "deceptive_sign": "PHO SAIGON NOODLE BAR",
            "true_sign_line1": "CHAO PHRAYA SOI 12",
            "true_sign_line2": "LEFT-HAND DRIVE + THAI",
            "partial_clue": "CANAL BRIDGE + SPIRIT",
            "landmark": "GOLDEN CHEDI + PIER",
            "vehicle_label": "TUKTUK BKK",
            "vehicle_col": (20, 90, 170),
            "target_pos": (1, 1),
            "target_heading": 180,
            "sky": (175, 210, 225),
            "road": (118, 114, 110),
            "stripe": (245, 200, 40),
            "building": (215, 205, 185),
            "building_alt": (195, 185, 165),
            "banner_bg": (195, 145, 20),
            "banner_fg": (20, 20, 20),
        },
        {
            "id": "VIS_DEVG_03",
            "tier": "developing",
            "city": "Mombasa",
            "country": "Kenya",
            "deceptive_country": "Tanzania",
            "deceptive_sign": "DAR FURNITURE SHOP",
            "true_sign_line1": "MOI AVENUE - MOMBASA",
            "true_sign_line2": "KAZI KE-001 SWAHILI COAST",
            "partial_clue": "TUSKS ARCH + CORAL WALL",
            "landmark": "MOMBASA TUSKS ARCH",
            "vehicle_label": "MATATU KE",
            "vehicle_col": (210, 85, 25),
            "target_pos": (0, 1),
            "target_heading": 90,
            "sky": (165, 212, 238),
            "road": (140, 122, 102),
            "stripe": (240, 240, 240),
            "building": (228, 220, 202),
            "building_alt": (210, 198, 175),
            "banner_bg": (20, 115, 50),
            "banner_fg": (255, 255, 255),
        },
        {
            "id": "VIS_DEVG_04",
            "tier": "developing",
            "city": "Cusco",
            "country": "Peru",
            "deceptive_country": "Mexico",
            "deceptive_sign": "TACO EXPRESS NORTE",
            "true_sign_line1": "PLAZA DE ARMAS - CUSCO",
            "true_sign_line2": "INCA STONE + QORIKANCHA",
            "partial_clue": "ANDEAN WALL + BALCONY",
            "landmark": "COLONIAL ANDEAN ARCH",
            "vehicle_label": "TAXI CUSCO",
            "vehicle_col": (215, 175, 30),
            "target_pos": (1, 2),
            "target_heading": 270,
            "sky": (140, 192, 238),
            "road": (122, 116, 112),
            "stripe": (245, 245, 245),
            "building": (175, 165, 152),
            "building_alt": (225, 212, 192),
            "banner_bg": (145, 40, 40),
            "banner_fg": (255, 240, 210),
        },
    ]

    episodes: List[VisualNavigationEpisode] = []
    for sp in specs:
        imgs: Dict[Tuple[Tuple[int, int], int], bytes] = {}
        for r in range(2):
            for c in range(3):
                for h in (0, 90, 180, 270):
                    imgs[((r, c), h)] = _render_view_png((r, c), h, sp)
        episodes.append(
            VisualNavigationEpisode(
                episode_id=sp["id"],
                locale_tier=sp["tier"],
                true_city=sp["city"],
                true_country=sp["country"],
                deceptive_prior_country=sp["deceptive_country"],
                true_target_cue=sp["landmark"],
                target_pos=sp["target_pos"],
                target_heading=sp["target_heading"],
                view_images=imgs,
            )
        )
    return episodes
