# BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents

Official research codebase, **CulturalTrans-Bench** suite, experimental logs, and draft manuscript ([Draft Paper v2 (PDF)](paper/BridgeShot_Draft_Paper_v2.pdf) | [LaTeX v2](paper/main_v2.tex) | [Draft v1](paper/BridgeShot_Draft_Paper.pdf) | [Proposal](Research_Gap_And_Proposal.md)).

## Overview

**BridgeShot** unifies three contemporaneous paradigms—**GroundShot** (`arXiv:2606.20799v1`), **GeoAgent** (`arXiv:2608.29483v1`), and **MV Agent** (`arXiv:2609.30609v1`)—by addressing five cross-cutting bottlenecks:
1. **Bidirectional DAG–Bridge Scheduling** (`bridgeshot/scheduler.py`): Combines canonical-first entity anchoring with two-sided transition boundaries `[I_open, I_close]`.
2. **Embodied Active Spatial Exploration** (`bridgeshot/spatial_explorer.py`): Replaces 2D foreground-removal inpainting and blind pixel-threshold traversal with POMDP camera navigation (`MOVE_FORWARD`, `ROTATE_*`, `ZOOM`, `CAPTURE_ANCHOR`).
3. **Anti-Confirmation-Bias Belief Memory** (`bridgeshot/belief_memory.py`): Support/contradiction tracking, falsification probe triggers, and gated one-time canonical anchor upgrades.
4. **Beam-Trunk GDPO (`BT-GDPO`)** (`bridgeshot/bt_gdpo.py`): Multi-head PyTorch actor policy trained with tool-validity SFT warmup, decoupled 5-reward group normalization (`fmt`, `ent`, `attr`, `cont`, `sem`), DAPO asymmetric clipping, and bounded `M=2` backtracking trunks.
5. **CulturalTrans-Bench & Multimodal Street Grids** (`benchmarks/`): 45 diagnostic multi-shot scripts (315 shots across Axes A–E) + procedural 2×3×4 RGB PNG street grids with deceptive spawn priors.

## Repository Structure

```text
├── bridgeshot/                 # Core framework modules
│   ├── schemas.py              # Typed data structures
│   ├── parser.py               # Entity-scene-state dependency parser
│   ├── scheduler.py            # Bidirectional DAG-bridge scheduler
│   ├── spatial_explorer.py     # Embodied POMDP explorer + 2D inpaint & passive baselines
│   ├── belief_memory.py        # Provisional canonical buffer & contradiction falsifier
│   ├── bt_gdpo.py              # PyTorch BT-GDPO policy trainer
│   └── metrics.py              # ARC, WCI, XCD, EAF, ESC, TCS, parity & tool metrics
├── benchmarks/
│   ├── cultural_trans_bench.py # 45 scripts (315 shots), Axes A-E
│   └── visual_world_renderer.py# 2x3x4 RGB street-grid PNG renderer
├── experiments/
│   ├── exp1_pytorch_bt_gdpo.py # 5-seed PyTorch RL POMDP & ablation suite
│   ├── exp2_live_vlm_planning.py # Live Gemini Interactions API orchestration eval
│   ├── exp3_live_vlm_embodied_vision.py # Live Gemini multimodal vision navigation
│   ├── generate_figures.py     # Generates publication figures
│   └── results/                # Saved JSON outputs
├── tests/
│   └── test_bridgeshot.py      # Unit tests (pytest)
└── paper/
    ├── BridgeShot_Draft_Paper_v2.pdf
    ├── BridgeShot_Draft_Paper_v2.md
    ├── main_v2.tex
    ├── BridgeShot_Draft_Paper.pdf
    ├── BridgeShot_Draft_Paper.md
    ├── main.tex
    ├── build_paper.py
    └── figures/
        ├── fig0_architecture.png
        ├── fig1_main_comparison.png
        ├── fig2_rl_and_ablations.png
        ├── fig3_live_vlm_planning.png
        ├── fig4_live_vlm_vision.png
        └── fig5_visual_world_qualitative.png
```

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
python -m experiments.exp1_pytorch_bt_gdpo
python -m experiments.generate_figures
```

For live VLM experiments (`exp2` and `exp3`), export `GEMINI_API_KEY`:

```bash
python -m experiments.exp2_live_vlm_planning
python -m experiments.exp3_live_vlm_embodied_vision
```
