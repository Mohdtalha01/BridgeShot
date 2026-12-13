# BridgeShot: Active Spatial Grounding & Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+"/>
  <img src="https://img.shields.io/badge/PyTorch-BT--GDPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch BT-GDPO"/>
  <img src="https://img.shields.io/badge/Live%20VLM-gemini--3.5--flash--lite-4285F4?style=flat-square&logo=google&logoColor=white" alt="Gemini Live API"/>
  <img src="https://img.shields.io/badge/Benchmark-CulturalTrans--Bench%20(45%20Scripts%20%7C%20315%20Shots)-2EA44F?style=flat-square" alt="CulturalTrans-Bench"/>
  <img src="https://img.shields.io/badge/Tests-7%2F7%20Passing-brightgreen?style=flat-square" alt="Pytest 7/7 Passing"/>
</p>

<p align="center">
  <a href="paper/BridgeShot_Draft_Paper_v2.pdf"><b>Draft Paper v2 (PDF)</b></a> &bull;
  <a href="paper/main_v2.tex"><b>LaTeX Source v2</b></a> &bull;
  <a href="paper/BridgeShot_Draft_Paper.pdf">Draft v1 (PDF)</a> &bull;
  <a href="Research_Gap_And_Proposal.md">Cross-Paper Research Proposal</a> &bull;
  <a href="experiments/results/">Experimental JSON Logs</a>
</p>

---

## Why BridgeShot? The "Film-Editor vs. Street-Navigator" Insight

At first glance, **multi-shot video generation** (*GroundShot* `arXiv:2606.20799v1`, *MV Agent* `arXiv:2609.30609v1`) and **embodied Street View geolocalization** (*GeoAgent* `arXiv:2608.29483v1`) look like unrelated problems. **BridgeShot** is built on a unifying discovery: **both tasks fail for the exact same structural reasons** because both are *partial-observability sequential VLM agents* caught in three coupled traps:

1. **The Film-Editor's Paradox (Scheduling vs. Continuity):**
   If you generate a movie strictly in narrative order (`Shot 0 → 1 → 2`), an occluded or wide opening shot seeds character memory poorly, causing identity drift downstream (*MV Agent*). If you instead jump straight to the clearest close-up first (`Shot 2 → 0 → 1`, *GroundShot*), character identity stays sharp—but shots are synthesized independently and **physical action continuity breaks across cuts**.
   > **BridgeShot's Fix:** Shoot the canonical close-up anchor *first*, then treat intermediate narrative shots as **two-sided boundary-value bridges** (`[I_open, I_close]`) pinned at *both* entry and exit frames.

2. **The Deceptive First Glance (Confirmation-Bias Lock-In):**
   *GeoAgent* proved empirically that when an embodied VLM's early hypothesis is misled (e.g., an occluding truck or ambiguous cue), extra exploration and self-reflection prompts actually **worsen** error. *GroundShot* falls into the same trap by locking the first `q >= 0.85` shot permanently, and *MV Agent* commits greedily to a single `M = 1` trunk per shot.
   > **BridgeShot's Fix:** Maintain a **falsifiable provisional belief buffer** (`BeliefStateMemory`) that tracks contradictions and allows a gated canonical upgrade, paired with **`M = 2` counterfactual beam trunks** whenever top-2 RL advantages sit within margin `< 0.35`.

3. **Blind Views & Static-RL Amnesia (2D Smearing + Tool Collapse):**
   *GroundShot* masks actors and 2D-inpaints backgrounds (leaving residual silhouettes), *MV Agent* samples passive traversal clips by pixel distance, and *GeoAgent* exposes `Geo-R1 7B` collapsing into `87.1%` invalid tool calls when static RL is applied without multi-step tool warmup.
   > **BridgeShot's Fix:** Replace 2D inpainting with an **Embodied Active Spatial Explorer** (`MOVE_FORWARD` penalized against blind spinning) and train a unified 4-head policy via **Tool-Validity SFT Warmup + Decoupled 5-Reward `BT-GDPO`**.

---

## Visual Architecture & Execution Flow

<p align="center">
  <img src="paper/figures/fig0_architecture.png" alt="BridgeShot Architecture Diagram" width="98%"/>
</p>

### How Non-Causal Anchors & Two-Sided Bridges Co-Exist (Interactive Flow)

Unlike strictly sequential rollouts (`0 → 1 → 2`) or unbridged DAG reordering, **BridgeShot** reorders shots by anchor quality (`EntityStateParser` + `BidirectionalScheduler`) while dynamically tagging every intermediate cut with two-sided boundaries and belief verification:

```mermaid
flowchart LR
    S["Input Script S (T shots, entities E)"] --> P["EntityStateParser: q_src + causal edges"]
    P --> D["BidirectionalScheduler (DAG priority: char > obj > loc)"]
    D -->|"Step 0: Peak-q Close-Up"| A["Shot 2: ANCHOR (Establishes Canonical Identity)"]
    A -->|"Step 1: Precedes Shot 2"| B["Shot 1: BIDIRECTIONAL_BRIDGE [I_open, I_close]"]
    A -->|"Step 2: Occluded Spawn"| E["ActiveSpatialExplorer (B_nav <= 5: MOVE_FORWARD + ZOOM)"]
    E --> M{"BeliefStateMemory: sim < 0.55 or attr < 0.60?"}
    M -->|"Yes (Weak Early Support <= 2)"| U["Falsification Probe + Gated Canonical Upgrade"]
    M -->|"No (Consistent)"| G["Frozen Generator G(p_t, C_t)"]
    U --> G
    B --> G
    G --> R["BT-GDPO (Tool SFT Warmup + 5-Reward GDPO + M=2 Beam)"]
    R -->|"Updates 4 Policy Heads"| D
```

### Module-by-Module Innovation Matrix

| Structural Bottleneck | Prior Work Failure Mode | BridgeShot Mechanism | Implementation |
| :--- | :--- | :--- | :--- |
| **G1: Scheduling vs. Continuity** | `GroundShot` breaks cuts; `MV Agent` drifts from weak early anchors | Anchor-first DAG + dynamic `ANCHOR` / `CAUSAL_FORWARD` / `BIDIRECTIONAL_BRIDGE` tagging | [`scheduler.py`](bridgeshot/scheduler.py) |
| **G2: Passive / Artifact Spatial Memory** | `GroundShot` 2D inpainting smears silhouettes; `MV Agent` uses blind traversal clips | 1-step POMDP explorer optimizing `U(v, k_t)` with anti-spin penalty (`lambda_spin = 0.12`) | [`spatial_explorer.py`](bridgeshot/spatial_explorer.py) |
| **G3: Confirmation-Bias Lock-In** | `GeoAgent` wrong-prior non-recovery; `MV Agent` greedy `M=1` trunk; permanent locks | Support/contradiction counters, falsification trigger, gated one-time canonical upgrade | [`belief_memory.py`](bridgeshot/belief_memory.py) |
| **G4: Tool Collapse & Partial RL** | `Geo-R1 7B` collapses (`87.1%` invalid tools); `MV Agent` freezes spatial/belief agents | 4-head actor + 45-step Tool SFT (`2.0x` loss weight) + DAPO clipping + `M=2` beam | [`bt_gdpo.py`](bridgeshot/bt_gdpo.py) |
| **G5: Metric & Cultural Skew** | Holistic ViCLIP hides ID swaps; `GeoAgent` shows `50–103%` Global South gap | Decoupled 5-reward GDPO (`fmt`, `ent`, `attr`, `cont`, `sem`) + `CulturalTrans-Bench` Axis E | [`metrics.py`](bridgeshot/metrics.py) |

---

## Visual Walkthrough: Deceptive Spawn Traps & Active Navigation

To test confirmation bias and cultural grounding outside synthetic vector spaces, [`visual_world_renderer.py`](benchmarks/visual_world_renderer.py) renders navigable **2×3×4 RGB PNG street grids** (`384×256`, 24 views per city) across Developed and Developing locales. At spawn `(0,0), h=0°`, an occluding delivery van displays a **deceptive foreign sign** (e.g., *"EXPORT TEA 101"* in Kyoto or *"MARRAKECH SPICE IMPORT"* in Jaipur). Passive 4-view baselines fail **100% of the time (`0.0%` accuracy)**, while active `MOVE_FORWARD` clears the occluder and `ROTATE` reveals authentic cultural landmarks:

<p align="center">
  <img src="paper/figures/fig5_visual_world_qualitative.png" alt="Qualitative Visual World Navigation Trajectories" width="96%"/>
</p>

---

## Key Experimental Visualizations & Verified Results

> **Experimental Scope Transparency:** Experiments were executed on a CPU-only workstation (12 cores, 8 GB RAM, no CUDA GPU). **Experiment 1** evaluates our full PyTorch `BT-GDPO` neural policy trainer inside a calibrated multi-shot POMDP simulation (explicitly modeling anchor drift, occlusion, 2D inpainting artifacts, confirmation bias, and cultural cue sparsity—*not* 14B DiT video rendering). **Experiments 2 & 3** execute **live zero-shot API inference with Google's `gemini-3.5-flash-lite`** on structured orchestration and rendered PNG navigation.

### 1. 5-Seed PyTorch `BT-GDPO` & Component Ablations (`N = 25` Held-Out Scripts)

<p align="center">
  <img src="paper/figures/fig1_main_comparison.png" alt="Main Comparison Bar Chart" width="96%"/>
</p>

<p align="center">
  <img src="paper/figures/fig2_rl_and_ablations.png" alt="RL Learning Curves and 4-Metric Component Ablations" width="96%"/>
</p>

| Method | ARC ↑ | ESC ↑ | TCS ↑ | EAF ↑ | CSC ↑ | Dyn | Trap Rec. (%) ↑ | Inv. Tool (%) ↓ | Δ_ARC Parity ↓ | Δ_EAF Parity ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive-Sequential | 0.709 | 0.555 | 0.788 | 0.616 | 0.622 | 0.719 | 16.0 | 0.0 | +0.062 | +0.089 |
| Static-RL (No Warmup / *Geo-R1*) | 0.769 | 0.582 | 0.778 | 0.621 | 0.680 | 0.720 | 16.0 | 71.7 | +0.092 | +0.150 |
| GroundShot-DAG (Training-Free) | 0.836 | 0.556 | 0.877 | 0.778 | 0.702 | 0.722 | 69.6 | 0.0 | +0.069 | +0.131 |
| MV-Agent (`Trunk-GDPO M=1`) | 0.837 | 0.641 | **0.972** | 0.666 | 0.698 | 0.718 | 16.0 | 0.0 | +0.063 | +0.088 |
| BridgeShot-Zero (Training-Free) | 0.899 | 0.849 | 0.970 | 0.868 | 0.820 | 0.719 | 86.4 | 0.0 | **-0.007** | -0.003 |
| **BridgeShot + BT-GDPO (Ours)** | **0.915** | **0.858** | 0.970 | **0.880** | **0.832** | 0.718 | **96.0** | **0.0** | **-0.007** | **-0.003** |
| *Ablation: w/o Bidirectional Bridges* | 0.910 | 0.858 | 0.896 | 0.880 | 0.831 | 0.721 | 92.8 | 0.0 | -0.006 | -0.006 |
| *Ablation: w/ 2D Inpaint (No Active Nav)* | 0.905 | 0.638 | 0.970 | 0.874 | 0.753 | 0.722 | 95.2 | 0.0 | +0.000 | -0.000 |
| *Ablation: w/ Irreversible Lock* | 0.849 | 0.857 | 0.971 | 0.865 | 0.813 | 0.721 | 16.0 | 0.0 | -0.011 | +0.002 |
| *Ablation: Holistic Reward Only* | 0.868 | 0.814 | 0.969 | 0.801 | 0.795 | 0.716 | 96.0 | 0.0 | +0.067 | +0.121 |

- **Every component is causally isolated:** Removing bidirectional bridges drops `TCS` (`0.970 → 0.896`); swapping active navigation for 2D inpainting crashes `ESC` (`0.858 → 0.638`); irreversible canonical locking collapses trap recovery (`96.0% → 16.0%`); and holistic-only RL drops `ARC` (`0.915 → 0.868`) while re-introducing cultural disparity (`Δ_EAF = +0.121`).
- **Zero static-shot reward hacking:** Motion dynamics (`Dyn = 0.718`) stay aligned with baselines (`0.718–0.722`).

### 2. Live Zero-Shot VLM Diagnostics (`gemini-3.5-flash-lite`)

<p align="center">
  <img src="paper/figures/fig3_live_vlm_planning.png" alt="Live VLM Planning" width="48%"/>
  <img src="paper/figures/fig4_live_vlm_vision.png" alt="Live Multimodal Vision Navigation" width="50%"/>
</p>

- **Zero-Shot Orchestration (Exp 2, `N = 8` scripts):** `BridgeShot` achieves **100.0% Entity F1** and **100.0% Leakage-Free** (eliminating inactive-entity leakage seen in `MV-Sequential` on `CTB_E_00/05/06`) and is the **only** configuration to falsify an injected Shot-0 deceptive prior (`12.5%` vs. `0.0%`), while exposing why zero-shot prompting struggles on simultaneous two-sided lexical boundaries (`63.4%`) without `BT-GDPO` RL.
- **Live Multimodal Vision Navigation (Exp 3, `N = 6` PNG worlds):** `Static-4View` scores **0.0%** on spawn delivery-van traps. `BridgeShot-Active` moves forward past spawn occluders in **100% of episodes** (`2.00` moves, `0.33` rotations vs. `Sequential-ReAct` stalling at spawn on Jaipur), lifting trap recovery to **33.3%** (`Kyoto`, `Melbourne`) while surfacing a **+66.7%** Developed–Developing gap that directly motivates RL navigation training.

---

## Repository Structure

```text
├── bridgeshot/                       # Core algorithmic modules
│   ├── schemas.py                    # Typed entities, shots, causal edges & nav logs
│   ├── parser.py                     # Entity-scene-state parser & q_src priors
│   ├── scheduler.py                  # Bidirectional DAG-bridge scheduler
│   ├── spatial_explorer.py           # Active POMDP explorer + 2D inpaint & passive baselines
│   ├── belief_memory.py              # Provisional canonical buffer & contradiction falsifier
│   ├── bt_gdpo.py                    # PyTorch 4-head actor & BT-GDPO RL trainer
│   └── metrics.py                    # ARC, WCI, XCD, EAF, ESC, TCS, CSC, Dyn & parity gap
├── benchmarks/
│   ├── cultural_trans_bench.py       # 45 scripts (315 shots), Axes A-E (20 train / 25 eval)
│   └── visual_world_renderer.py      # 2x3x4 RGB PNG street-grid renderer (384x256)
├── experiments/
│   ├── exp1_pytorch_bt_gdpo.py       # 5-seed PyTorch RL POMDP & ablation suite
│   ├── exp2_live_vlm_planning.py     # Live Gemini Interactions API orchestration eval
│   ├── exp3_live_vlm_embodied_vision.py # Live Gemini multimodal vision navigation
│   ├── generate_figures.py           # Generates all paper & README figures
│   └── results/                      # Saved JSON outputs (exp1, exp2, exp3)
├── tests/
│   └── test_bridgeshot.py            # 7 unit tests verifying core invariants (pytest)
└── paper/
    ├── BridgeShot_Draft_Paper_v2.pdf # Optimized 5-page v2 manuscript
    ├── BridgeShot_Draft_Paper_v2.md  # Version 2 Markdown manuscript
    ├── main_v2.tex                   # Version 2 Overleaf-ready LaTeX source
    ├── BridgeShot_Draft_Paper.pdf    # Initial v1 draft
    ├── build_paper.py                # Reproducible Markdown/LaTeX/PDF builder
    └── figures/                      # fig0..fig5 publication visuals
```

---

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt
python -m pytest -v
python -m experiments.exp1_pytorch_bt_gdpo
python -m experiments.generate_figures
python paper/build_paper.py
```

For live VLM experiments (`exp2` and `exp3`), export `GEMINI_API_KEY`:

```bash
python -m experiments.exp2_live_vlm_planning
python -m experiments.exp3_live_vlm_embodied_vision
```
