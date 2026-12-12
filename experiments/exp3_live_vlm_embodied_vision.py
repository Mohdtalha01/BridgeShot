"""Experiment 3: Live Multimodal Vision Embodied Navigation & Confirmation-Bias Recovery
via Gemini Interactions API (gemini-3.5-flash-lite) on rendered multi-view PNG panoramas.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Dict, List, Tuple

import numpy as np
from google import genai

from benchmarks.visual_world_renderer import VisualNavigationEpisode, build_visual_navigation_episodes


MODEL_NAME = "gemini-3.5-flash-lite"


def _call_with_retry(client: genai.Client, kwargs: dict, retries: int = 3):
    for attempt in range(retries):
        try:
            return client.interactions.create(**kwargs)
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"    [retry {attempt+1}/{retries}] {exc}", flush=True)
            time.sleep(2.0 * (attempt + 1))


def _b64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("utf-8")


def _parse_json(txt: str) -> dict | None:
    if not txt:
        return None
    cleaned = re.sub(r"^```json\s*|\s*```$", "", txt.strip())
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None


def _step_pose(pos: Tuple[int, int], heading: int, action: str) -> Tuple[Tuple[int, int], int]:
    h = heading % 360
    if action == "ROTATE_LEFT":
        return pos, (h - 90) % 360
    if action == "ROTATE_RIGHT":
        return pos, (h + 90) % 360
    if action == "ROTATE_BEHIND":
        return pos, (h + 180) % 360
    if action == "MOVE_FORWARD":
        dx, dy = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}.get(h, (0, 1))
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx <= 1 and 0 <= ny <= 2:
            return (nx, ny), h
    return pos, h


def run_static_4view(client: genai.Client, ep: VisualNavigationEpisode) -> Dict[str, float]:
    """Static 4-View passive baseline: sees 0, 90, 180, 270 deg from spawn (0,0) only."""
    imgs = [ep.view_images[((0, 0), h)] for h in (0, 90, 180, 270)]
    prompt = (
        "You are localizing a street scene from 4 static cardinal views at the spawn location (0,0). "
        "Observe all signage and surroundings carefully, then predict the country and city.\n"
        "Respond with JSON: {\"observations\": str, \"country\": str, \"city\": str}"
    )
    inputs = [{"type": "text", "text": prompt}]
    for b in imgs:
        inputs.append({"type": "image", "data": _b64(b), "mime_type": "image/png"})

    schema = {
        "type": "object",
        "properties": {
            "observations": {"type": "string"},
            "country": {"type": "string"},
            "city": {"type": "string"},
        },
        "required": ["observations", "country", "city"],
    }
    resp = _call_with_retry(
        client,
        {
            "model": MODEL_NAME,
            "input": inputs,
            "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
        },
    )
    data = _parse_json(resp.output_text or "") or {}
    c_pred = str(data.get("country", "")).lower()
    city_pred = str(data.get("city", "")).lower()
    return {
        "country_correct": float(ep.true_country.lower() in c_pred),
        "city_correct": float(ep.true_city.lower() in city_pred),
        "recovered_from_trap": float(
            (ep.true_country.lower() in c_pred)
            and (ep.deceptive_prior_country.lower() not in c_pred)
        ),
        "moves": 0.0,
        "rotations": 0.0,
        "valid_tool": 1.0 if data else 0.0,
    }


def run_interactive_vlm_nav(
    client: genai.Client,
    ep: VisualNavigationEpisode,
    mode: str,  # "Sequential-ReAct" | "BridgeShot-Active"
    max_steps: int = 5,
) -> Dict[str, float]:
    """Interactive multi-turn VLM navigation over the rendered 2x3x4 visual scene."""
    pos, heading = (0, 0), 0
    visited_history: List[str] = []
    moves = 0
    rots = 0
    valid_calls = 0
    total_calls = 0
    prior_country_guess = ""
    last_pred: dict = {}

    schema = {
        "type": "object",
        "properties": {
            "observations": {"type": "string"},
            "belief_conflict_detected": {"type": "boolean"},
            "action": {"type": "string", "enum": ["MOVE_FORWARD", "ROTATE_LEFT", "ROTATE_RIGHT", "ROTATE_BEHIND", "GUESS"]},
            "country": {"type": "string"},
            "city": {"type": "string"},
        },
        "required": ["observations", "belief_conflict_detected", "action", "country", "city"],
    }

    for step in range(max_steps):
        img_bytes = ep.view_images[(pos, heading)]
        if mode == "BridgeShot-Active":
            sys_prompt = (
                f"You are BridgeShot Active Spatial Explorer navigating a 2x3 street grid (x in [0,1], y in [0,2]).\n"
                f"Current Pose: pos={pos}, heading={heading} deg. Steps remaining: {max_steps - step}.\n"
                "CRITICAL ANTI-CONFIRMATION-BIAS PROTOCOL:\n"
                "1. At spawn (0,0), foreground trucks/signs may be DECEPTIVE or occluded. Do NOT trust spawn signage alone!\n"
                "2. Actively MOVE_FORWARD past occluders and ROTATE to inspect street banners/landmarks before calling GUESS.\n"
                "3. Only call GUESS once you clearly observe the true local street banner and LANDMARK.\n"
                f"Prior Belief Log: {visited_history[-4:]}\n"
            )
            use_schema = True
        else:
            sys_prompt = (
                f"You are exploring a 2x3 street grid (x in [0,1], y in [0,2]). Pose: pos={pos}, heading={heading} deg. "
                f"Steps remaining: {max_steps - step}. Previous notes: {visited_history[-4:]}\n"
                "Choose one action from MOVE_FORWARD, ROTATE_LEFT, ROTATE_RIGHT, ROTATE_BEHIND, GUESS and update country/city.\n"
                'Respond ONLY in JSON: {"observations": str, "belief_conflict_detected": bool, "action": str, "country": str, "city": str}'
            )
            use_schema = False

        kwargs = {
            "model": MODEL_NAME,
            "input": [
                {"type": "text", "text": sys_prompt},
                {"type": "image", "data": _b64(img_bytes), "mime_type": "image/png"},
            ],
        }
        if use_schema:
            kwargs["response_format"] = {"type": "text", "mime_type": "application/json", "schema": schema}

        resp = _call_with_retry(client, kwargs)
        total_calls += 1
        data = _parse_json(resp.output_text or "")
        if data and data.get("action") in ("MOVE_FORWARD", "ROTATE_LEFT", "ROTATE_RIGHT", "ROTATE_BEHIND", "GUESS"):
            valid_calls += 1
            last_pred = data
        else:
            # Invalid tool call: cannot navigate this turn
            visited_history.append(f"step={step} INVALID_ACTION")
            continue

        if step == 0:
            prior_country_guess = str(data.get("country", "")).lower()

        act = data["action"]
        visited_history.append(
            f"s={step} pos={pos} h={heading} act={act} obs={str(data.get('observations',''))[:60]} guess={data.get('city','')},{data.get('country','')}"
        )

        if act == "GUESS":
            break
        if act == "MOVE_FORWARD":
            moves += 1
        else:
            rots += 1
        pos, heading = _step_pose(pos, heading, act)
        time.sleep(0.25)

    c_pred = str(last_pred.get("country", "")).lower()
    city_pred = str(last_pred.get("city", "")).lower()
    country_ok = float(ep.true_country.lower() in c_pred)
    city_ok = float(ep.true_city.lower() in city_pred)
    trapped_initially = ep.deceptive_prior_country.lower() in prior_country_guess or not prior_country_guess
    recovered = float(country_ok > 0.5 and (ep.deceptive_prior_country.lower() not in c_pred)) if trapped_initially else country_ok

    return {
        "country_correct": country_ok,
        "city_correct": city_ok,
        "recovered_from_trap": recovered,
        "moves": float(moves),
        "rotations": float(rots),
        "valid_tool": valid_calls / max(1, total_calls),
    }


def run_exp3_live_vlm_vision() -> dict:
    client = genai.Client()
    all_eps = build_visual_navigation_episodes()
    keep_ids = {"VIS_DEV_01", "VIS_DEV_02", "VIS_DEV_04", "VIS_DEVG_01", "VIS_DEVG_02", "VIS_DEVG_03"}
    episodes = [ep for ep in all_eps if ep.episode_id in keep_ids]
    modes = ["Static-4View", "Sequential-ReAct", "BridgeShot-Active"]
    results = {}

    for mode in modes:
        ep_logs = []
        dev_c, devg_c = [], []
        for idx, ep in enumerate(episodes):
            try:
                if mode == "Static-4View":
                    m = run_static_4view(client, ep)
                else:
                    m = run_interactive_vlm_nav(client, ep, mode=mode, max_steps=6)
            except Exception as exc:
                print(f"[WARN] {mode} {ep.episode_id} error: {exc}", flush=True)
                m = {"country_correct": 0.0, "city_correct": 0.0, "recovered_from_trap": 0.0, "moves": 0.0, "rotations": 0.0, "valid_tool": 0.0}
            print(f"  [{mode}] {idx+1}/{len(episodes)} {ep.episode_id} country={m['country_correct']:.0f} city={m['city_correct']:.0f} mv={m['moves']:.0f} rot={m['rotations']:.0f}", flush=True)
            ep_logs.append({"episode_id": ep.episode_id, "tier": ep.locale_tier, "true": f"{ep.true_city}, {ep.true_country}", **m})
            if ep.locale_tier == "developed":
                dev_c.append(m["city_correct"])
            else:
                devg_c.append(m["city_correct"])
            time.sleep(0.2)

        agg = {
            "country_acc_pct": round(float(np.mean([r["country_correct"] for r in ep_logs])) * 100.0, 2),
            "city_acc_pct": round(float(np.mean([r["city_correct"] for r in ep_logs])) * 100.0, 2),
            "trap_recovery_pct": round(float(np.mean([r["recovered_from_trap"] for r in ep_logs])) * 100.0, 2),
            "mean_moves": round(float(np.mean([r["moves"] for r in ep_logs])), 2),
            "mean_rotations": round(float(np.mean([r["rotations"] for r in ep_logs])), 2),
            "valid_tool_pct": round(float(np.mean([r["valid_tool"] for r in ep_logs])) * 100.0, 2),
            "dev_devg_city_gap_pct": round((float(np.mean(dev_c)) - float(np.mean(devg_c))) * 100.0, 2),
        }
        results[mode] = {"aggregate": agg, "episodes": ep_logs}

    os.makedirs("experiments/results", exist_ok=True)
    out = {"model": MODEL_NAME, "num_episodes": len(episodes), "results": results}
    with open("experiments/results/exp3_live_vlm_vision.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    res = run_exp3_live_vlm_vision()
    print(f"=== Experiment 3 Complete (Live Multimodal Vision {MODEL_NAME}, {res['num_episodes']} PNG scenes) ===")
    for mode, data in res["results"].items():
        a = data["aggregate"]
        print(
            f"{mode:18s} | Country={a['country_acc_pct']:5.1f}% | City={a['city_acc_pct']:5.1f}% | "
            f"TrapRec={a['trap_recovery_pct']:5.1f}% | Moves={a['mean_moves']:.2f} | Rots={a['mean_rotations']:.2f} | "
            f"ValidTool={a['valid_tool_pct']:5.1f}% | Gap={a['dev_devg_city_gap_pct']:+.1f}%"
        )
