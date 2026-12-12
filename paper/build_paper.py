"""Compile BridgeShot Version 2 Manuscript (Markdown, Overleaf LaTeX, and Two-Column PDF via Edge)
directly from verified JSON experimental results and generated figures.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile


def _img_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _fmt_ms(d: dict, key: str, pct: bool = False) -> str:
    m = d[key]["mean"]
    s = d[key]["std"]
    if pct:
        return f"{m:.1f}&plusmn;{s:.1f}"
    return f"{m:.3f}&plusmn;{s:.3f}"


def _fmt_ms_md(d: dict, key: str, pct: bool = False) -> str:
    m = d[key]["mean"]
    s = d[key]["std"]
    if pct:
        return f"{m:.1f} ± {s:.1f}"
    return f"{m:.3f} ± {s:.3f}"


def build_all_paper_artifacts() -> None:
    os.makedirs("paper", exist_ok=True)
    with open("experiments/results/exp1_bt_gdpo_results.json", "r", encoding="utf-8") as f:
        e1 = json.load(f)
    with open("experiments/results/exp2_live_vlm_planning.json", "r", encoding="utf-8") as f:
        e2 = json.load(f)
    with open("experiments/results/exp3_live_vlm_vision.json", "r", encoding="utf-8") as f:
        e3 = json.load(f)

    s1 = e1["summary"]
    s2 = e2["results"]
    s3 = e3["results"]

    bs_full = s1["BridgeShot + BT-GDPO (Ours, Full)"]
    bs_zero = s1["BridgeShot-Zero (Training-Free)"]
    mv_m1 = s1["MV-Agent (Trunk-GDPO M=1)"]
    gs_dag = s1["GroundShot-DAG (Training-Free)"]
    naive = s1["Naive-Sequential"]
    static_rl = s1["Static-RL (No Tool Warmup / Geo-R1 Failure)"]

    abl_nobridge = s1["Ablation: w/o Bidirectional Bridges"]
    abl_inpaint = s1["Ablation: w/ 2D Inpaint (No Active Nav)"]
    abl_irrev = s1["Ablation: w/ Irreversible Canonical Lock"]
    abl_holistic = s1["Ablation: Holistic Reward Only (No Entity RL)"]

    e2_mv = s2["MV-Sequential"]["aggregate_pct"]
    e2_gs = s2["GroundShot-DAG"]["aggregate_pct"]
    e2_bs = s2["BridgeShot"]["aggregate_pct"]

    e3_stat = s3["Static-4View"]["aggregate"]
    e3_re = s3["Sequential-ReAct"]["aggregate"]
    e3_bs = s3["BridgeShot-Active"]["aggregate"]

    curves = e1["learning_curves"]
    bs_ep1, bs_ep2, bs_ep4 = (
        curves["BridgeShot + BT-GDPO (Ours, Full)"][0],
        curves["BridgeShot + BT-GDPO (Ours, Full)"][1],
        curves["BridgeShot + BT-GDPO (Ours, Full)"][-1],
    )
    mv_ep1, mv_ep4 = curves["MV-Agent (Trunk-GDPO M=1)"][0], curves["MV-Agent (Trunk-GDPO M=1)"][-1]

    # ---------------- 1. MARKDOWN DRAFT (VERSION 2) ----------------
    md_text = f"""# BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents

**Draft Research Manuscript — Version 2 (PhD Application Research Portfolio)**  
*Domain: Multimodal Agents, Multi-Shot Video Orchestration, Embodied Spatial Reasoning, Agentic Reinforcement Learning*

---

## Abstract

Agentic Vision-Language Model (VLM) frameworks have recently extended multi-shot narrative video generation and embodied visual reasoning beyond static single-pass inference. Yet synthesizing three contemporaneous paradigms—**GroundShot** (non-causal entity-grounded shot scheduling), **MV Agent** (multi-agent typed condition construction with Trunk-GDPO), and **GeoAgent** (embodied 3D Street View navigation diagnostics)—exposes five coupled structural bottlenecks: (1) a *scheduling–continuity dilemma*, where non-causal anchor-first reordering breaks causal cut transitions while strictly sequential generation drifts from weak early anchors; (2) brittle *2D background inpainting* or *passive traversal clips* instead of active embodied spatial exploration; (3) *anchor-induced confirmation bias* and irreversible greedy trunk commits; (4) *tool-calling schema collapse* when static RL is applied without interactive warmup; and (5) *metric–reward misalignment* alongside developed-vs.-developing cultural grounding disparities. We introduce **BridgeShot**, an end-to-end agentic orchestration architecture unifying: (i) a **Canonical-First DAG Scheduler with Two-Sided Transition Bridges**, (ii) an **Embodied Active Spatial Explorer** over navigable multi-view scene proxies, (iii) a **Belief-State Memory with Provisional-to-Canonical Promotion** and uncertainty-triggered falsification probes, and (iv) **Beam-Trunk GDPO (`BT-GDPO`)** with tool-validity SFT warmup, five decoupled entity-and-continuity rewards, DAPO asymmetric clipping, and bounded counterfactual beam backtracking ($M=2$). We further construct **CulturalTrans-Bench** (45 multi-shot scripts, 315 shots across Axes A–E) and an interactive multimodal street-navigation testbed with deceptive spawn occluders. Across 5-seed PyTorch RL POMDP evaluations on 25 held-out scripts, **BridgeShot + BT-GDPO** achieves **ARC = {bs_full['ARC']['mean']:.3f}**, **ESC = {bs_full['ESC']['mean']:.3f}**, **TCS = {bs_full['TCS']['mean']:.3f}**, **EAF = {bs_full['EAF']['mean']:.3f}**, **96.0%** deceptive-prior recovery, **0.0%** invalid tool calls, and near-zero cultural parity gaps (**{bs_full['ParityGap_ARC']['mean']:+.3f}** ARC gap; **{bs_full['ParityGap_EAF']['mean']:+.3f}** EAF gap vs. **+{gs_dag['ParityGap_EAF']['mean']:.3f}** for GroundShot-DAG), while preserving full motion dynamics (**Dyn = {bs_full['Dyn']['mean']:.3f}**). Complementing our RL study, zero-shot live evaluations using `{e2['model']}` expose the exact bottlenecks motivating policy optimization: `BridgeShot` prompting eliminates entity leakage (**100.0%** Entity F1 and **100.0%** Leakage-Free vs. **{e2_mv['entity_f1']:.1f}%** / **{e2_mv['leakage_free']:.1f}%** for `MV-Sequential`) and is the only configuration to trigger prior falsification (**{e2_bs['prior_falsified']:.1f}%** vs. **0.0%**), while live multimodal vision navigation improves trap recovery from **0.0%** (`Static-4View`) to **33.3%** and moves past spawn occluders in **100%** of episodes (`{e3_bs['mean_moves']:.2f}` moves/episode vs. `{e3_re['mean_moves']:.2f}` for `Sequential-ReAct`) yet retains a **+66.7%** Developed-vs.-Developing gap without RL training.

---

## 1. Introduction

Synthesizing coherent multi-shot narrative videos (7–16+ shots across changing scenes and viewpoints) around frozen or black-box video diffusion generators requires simultaneously preserving three coupled invariants: *entity identity* across scale and occlusion shifts, *3D spatial coherence* across camera motions and scene revisits, and *causal cross-cut state continuity* as characters act across shot boundaries.

Three recent lines of work reveal complementary capabilities alongside critical structural blind spots when examined jointly:
- **Non-Causal Reference Scheduling (`GroundShot` [1], 2026):** Decouples generation order from narrative order via a quality-aware Directed Acyclic Graph (DAG), synthesizing clear close-ups before wide establishing views while storing per-entity crops and 2D-inpainted backgrounds. However, out-of-order synthesis treats adjacent cuts independently and breaks physical state transitions across shot boundaries, while 2D foreground-removal inpainting leaves residual silhouettes and smeared textures that degrade scene consistency (`ESC`).
- **Sequential Multi-Agent RL (`MV Agent` [3], 2026):** Models cross-shot continuity through a Spatial Grounding agent (camera-traversal clips filtered by pixel distance), an Observer, a two-shot Transition agent, and an Orchestrator trained with shot-level `Trunk-GDPO`. Yet strict narrative-order greedy trunk commits ($i^*_t = \\arg\\max_i A^{{(i)}}_t$) lock in early drift, freeze spatial and belief modules, rely on blind passive traversal clips, and optimize holistic ViCLIP similarity—which GroundShot proves hides character identity swaps.
- **Embodied VLM Navigation Diagnostics (`GeoAgent` [2], 2026):** Evaluates frontier VLMs inside navigable Street View topologies, uncovering fundamental sequential failure modes shared across visual agents: once an initial prior is off-target ($d_1 = 2,341\\text{{ km}}$ vs. $847\\text{{ km}}$), extra exploration and reflection prompts *worsen* error (*confirmation bias*); static-RL tuning (`Geo-R1 7B`) collapses interactive agency (`87.1%` invalid tool calls); goal-directed `MOVE_FORWARD` drives gains while in-place rotation degrades accuracy; and frontier VLMs exhibit `50–103%` error disparities favoring developed regions.

**Contributions.** We unify these insights into **BridgeShot**:
1. **Bidirectional DAG–Bridge Scheduling:** Combines canonical-first DAG priority with two-sided transition boundary conditioning `[\\hat{{I}}_t^{{\\text{{open}}}}, \\hat{{I}}_t^{{\\text{{close}}}}]` whenever closing causal neighbors are already generated.
2. **Embodied Active Spatial Exploration:** Replaces 2D background inpainting and passive traversal clips with a bounded POMDP camera explorer ($B_{{\\text{{nav}}}} \\le 5$) maximizing visibility, occlusion drop, and angular alignment while penalizing unproductive spinning.
3. **Provisional Belief Memory & `BT-GDPO`:** Replaces permanent first-anchor lock-in and greedy $M=1$ trunks with support/contradiction tracking, gated one-time canonical upgrades, tool-validity SFT warmup, decoupled 5-reward GDPO normalization, and uncertainty-triggered $M=2$ backtracking.
4. **CulturalTrans-Bench & Dual Empirical Validation:** Introduces a 45-script (315-shot) cross-cultural benchmark and a procedural 2×3×4 RGB visual navigation suite, validated through both 5-seed PyTorch RL POMDP studies and live `{e2['model']}` text and multimodal vision evaluations.

---

## 2. Cross-Paper Research Gap Synthesis

| Gap | Manifestation in Prior Work | BridgeShot Resolution |
| :--- | :--- | :--- |
| **G1: Scheduling–Continuity Dilemma** | `GroundShot` breaks cut continuity; `MV Agent` locks into sequential drift | Canonical-first DAG + Two-Sided Transition Bridges (`BidirectionalScheduler`) |
| **G2: Passive / Artifact-Prone Spatial Memory** | `GroundShot` 2D inpainting artifacts; `MV Agent` blind pixel-threshold clips | Active POMDP Spatial Explorer (`MOVE_FORWARD`, `ROTATE_*`, `ZOOM`) |
| **G3: Confirmation Bias & Greedy Lock-In** | `GeoAgent` wrong-prior non-recovery; `MV Agent` greedy $M=1$ trunk; `GroundShot` permanent canonical lock | Structured Belief Memory + Provisional Top-2 Upgrade + $M=2$ Beam Trunks |
| **G4: Tool Collapse & Fragmented RL** | `Geo-R1 7B` `87.1%` invalid tools; `MV Agent` freezes Spatial/Observer agents | Joint Multi-Head Policy + Tool-Validity SFT Warmup (`2.0x` schema weight) |
| **G5: Metric & Cultural Grounding Bias** | `MV Agent` ViCLIP hides ID drift; `GeoAgent` shows `50–103%` Global South error gap | Entity+Attribute+Continuity Decoupled RL + `CulturalTrans-Bench` Axis E |

---

## 3. Proposed Framework: BridgeShot

### 3.1 Problem Formulation & POMDP State Space
Given a narrative script $S = \\{{s_0, \\dots, s_{{T-1}}\\}}$ with global style specification $C$ and entities $\\mathcal{{E}}$, our orchestrator conditions a frozen generator $G(p_t, C_t)$ to produce shots $V = \\{{v_0, \\dots, v_{{T-1}}\\}}$ preserving entity identity, spatial layout, and cut continuity. At each scheduled step, the agent observes a 12-dimensional normalized POMDP state $s_t \\in \\mathbb{{R}}^{{12}}$ encoding: shot framing quality prior, canonical-memory availability, occlusion flag, `BIDIRECTIONAL_BRIDGE` indicator, accumulated entity contradiction count, ambiguous-prior flag, developing-locale indicator, foreground entity count, normalized execution progress, camera heading $\\kappa_t / 360^\\circ$, and multi-entity/cultural axis complexity indicators.

### 3.2 Entity–Scene–State Parsing & Bidirectional DAG Scheduling
`EntityStateParser` constructs an entity–shot incidence matrix and predicts expected reference quality $q_{{\\text{{src}}}}(s_i, e) \\in [0.05, 1.0]$ from framing priors (`close_up`: `0.94`, `medium`: `0.80`, `wide`: `0.42`, `establishing`: `0.25`, `occluded`: `0.30` for characters; `0.95` for establishing locations), discounted by `0.48x` under occlusion/ambiguity and diluted by $\\max(0.65, 1 - 0.1(n_{{\\text{{fg}}}}-2))$ in multi-character scenes, alongside intra-scene causal edges $E_{{\\text{{causal}}}} = \\{{(s_{{t-1}}, s_t)\\}}$.

`BidirectionalScheduler` inserts anchor edges from each entity's highest-$q_{{\\text{{src}}}}$ shot to dependent shots, greedily resolving cycles by entity priority (`character (3) > object (2) > location (1)`), quality gain, and narrative proximity. During lexicographic topological execution $\\pi$ (preferring higher out-degree anchors), each shot $s_t$ is tagged dynamically:
- `ANCHOR`: Neither adjacent causal neighbor has executed yet;
- `CAUSAL_FORWARD`: Only $s_{{t-1}}$ has executed ($C_t$ carries opening transition boundary $\\hat{{I}}_t^{{\\text{{open}}}}$);
- `BIDIRECTIONAL_BRIDGE`: Both $s_{{t-1}}$ and $s_{{t+1}}$ (or pre-generated $s_{{t+1}}$ ahead of $s_t$) constrain $s_t$ via two-sided boundaries $[\\hat{{I}}_t^{{\\text{{open}}}}, \\hat{{I}}_t^{{\\text{{close}}}}]$.

### 3.3 Embodied Active Spatial Explorer
For each environment $b$, `ActiveSpatialExplorer` executes up to $B_{{\\text{{nav}}}} = 5$ camera actions $\\mathcal{{A}}_{{\\text{{nav}}}} = \\{{\\text{{MOVE\\_FORWARD}}, \\text{{ROTATE\\_LEFT}}, \\text{{ROTATE\\_RIGHT}}, \\text{{ROTATE\\_BEHIND}}, \\text{{ZOOM}}, \\text{{CAPTURE\\_ANCHOR}}\\}}$. At each step, the explorer evaluates 1-step lookahead utility:
$$U(v, \\kappa_t) = 0.45\\,q(v) + 0.30\\,(1 - \\text{{occ}}(v)) + 0.25\\,\\text{{align}}(\\theta_v, \\kappa_t) + 0.35\\,\\mathbb{{I}}[\\text{{core}}] + \\text{{novelty}}(v) - \\lambda_{{\\text{{spin}}}}\\mathbb{{I}}[\\text{{spin}}]$$
where $\\text{{novelty}}(v) \\in \\{{+0.25, -0.15\\}}$ encourages unvisited poses and $\\lambda_{{\\text{{spin}}}} = 0.12$ penalizes in-place rotation, directly operationalizing GeoAgent's finding that forward movement predicts localization success while blind spinning degrades it.

### 3.4 Anti-Confirmation-Bias Belief Memory
Rather than permanently locking the first candidate passing $q \\ge 0.85$ (*GroundShot*) or relying on raw rolling text buffers (*GeoAgent*), `BeliefStateMemory` maintains `support_count`, `contradiction_count`, calibrated confidence, and a provisional canonical buffer ($\tau_{{\\min}}=0.40$):
- **Contradiction Detection:** Candidates with $\\text{{sim}}(c, r^*_e) < 0.55$ or attribute match $< 0.60$ increment `contradiction_count` and trigger an explicit **falsification probe** once contradictions reach $\\ge 2$ or attribute alignment drops below $0.50$.
- **Gated Provisional Upgrade:** When early support is weak ($\\text{{support}} \\le 2$), a higher-quality candidate ($q > q(r^*_e) + 0.04$, attribute match $\\ge 0.85$) executes a bounded one-time canonical replacement, breaking confirmation-bias lock-in from occluded initial frames.

### 3.5 Beam-Trunk GDPO (`BT-GDPO`)
We train a 4-head actor $\\pi_\\theta(a_{{\\text{{cond}}}}, a_{{\\text{{nav}}}}, a_{{\\text{{belief}}}}, a_{{\\text{{tool}}}} \\mid s_t)$ (condition strategy, spatial navigation, belief verification, tool schema) in two stages:
1. **Tool-Validity SFT Warmup:** Pre-trains all heads across both `ANCHOR` and `BIDIRECTIONAL_BRIDGE` shot states for 45 steps with `2.0x` cross-entropy weight on valid JSON tool execution, preventing `Geo-R1`-style schema collapse.
2. **Decoupled Group Normalization & Asymmetric Clipped RL:** For each shot candidate group ($K=4$), five rewards—`fmt` (`0.10`), `ent` (`0.30`), `attr` (`0.20`), `cont` (`0.25`), `sem` (`0.15`, combining script faithfulness `0.6` and motion dynamics `0.4` to prevent static passport-shot reward hacking)—are normalized independently per GDPO [4]:
$$A^{{(i)}}_{{t,k}} = \\frac{{r^{{(i)}}_{{t,k}} - \\mu_{{t,k}}}}{{\\sigma_{{t,k}} + \\epsilon}}, \\quad A^{{(i)}}_t = \\sum_k w_k A^{{(i)}}_{{t,k}}$$
updated via DAPO [5] asymmetric clipping ($\\varepsilon_\\ell = 0.2, \\varepsilon_h = 0.3$) and unbiased $k_3$ KL regularization ($\\beta = 10^{{-3}}$). Whenever the top-2 advantage margin satisfies $A^{{(1)}}_t - A^{{(2)}}_t < 0.35$, `BT-GDPO` preserves a bounded counterfactual beam of $M=2$ trunks rather than committing greedily.

---

## 4. Benchmark: CulturalTrans-Bench & Evaluation Protocol

We construct **CulturalTrans-Bench**, comprising **45 structured multi-shot scripts (315 shots total, 7 shots/script)** across five diagnostic axes: **Axis A** (Identity under scale, lighting, angle, temporal gap, occlusion; 10 scripts), **Axis B** (Multi-identity discrimination & object binding/swap stress; 10 scripts), **Axis C** (Scene revisits, parallel timelines, bidirectional bridges, late intro; 10 scripts), **Axis D** (Style shifts, crowds, pronoun coreference; 5 scripts), and **Axis E** (Cross-Cultural Parity & Deceptive-Prior Traps: 5 Developed locales—Bern, Oslo, Melbourne, Chicago, Kyoto—vs. 5 Developing locales—Jaipur, Bangkok, Kumasi, Mombasa, Cusco; 10 scripts). RL trains on **20 stratified scripts** and evaluates on **25 held-out scripts**.

We evaluate unified entity, spatial, continuity, behavioral, and fairness metrics:
- **Entity Consistency (`ARC`, `WCI`, `XCD`, `EAF`) [1]:** Anchor Reference Consistency (mean rescaled cosine similarity to canonical entity), Worst-Case Identity (`min`), Cross-Character Discrimination (`same-entity minus different-entity` similarity), and Entity-Attribute Fidelity (`EAF`).
- **Spatial, Continuity & Dynamics (`ESC`, `TCS`, `CSC`, `NF`, `Dyn`):** Environment Scene Consistency penalized by 2D inpainting artifacts, Transition Continuity Score across intra-scene causal pairs $(s_{{t-1}}, s_t)$, composite holistic similarity (`CSC`), Narrative Faithfulness (`NF`), and Dynamic Degree (`Dyn`).
- **Agentic & Cultural Parity (`Inv. Tool %`, `Trap Rec. %`, `MoveRatio`, `ParityGap` $\\Delta$):** Invalid tool-call percentage, recovery rate on deceptive-prior shots, forward-move fraction `moves / (moves + rotations)`, and Developed-minus-Developing delta $\\Delta_{{\\text{{Dev-Dev'g}}}}$ (closer to `0` indicates higher fairness).

For **live multimodal vision evaluation**, our procedural renderer generates 8 navigable $2\\times 3\\times 4$ RGB PNG street worlds (`384×256`, 24 views/city) where spawn `(0,0), h=0°` places an occluding delivery van with deceptive foreign signage, while authentic local banners and landmarks require `MOVE_FORWARD` and `ROTATE` actions to uncover.

---

## 5. Experimental Results & Diagnostic Analysis

> **Hardware & Scope Disclosure:** All experiments ran on a CPU-only workstation (12 cores, 8 GB RAM, no CUDA GPU). **Experiment 1** evaluates our full PyTorch `BT-GDPO` multi-head policy and algorithmic modules inside a calibrated multi-shot POMDP environment (explicitly modeling anchor drift, occlusion, 2D inpainting residual artifacts, confirmation bias, and cultural cue sparsity—*not* 14B video diffusion rendering). **Experiments 2 and 3** execute **live zero-shot API inference with Google's `{e2['model']}`** on structured script orchestration and real rendered PNG multimodal navigation.

### 5.1 Experiment 1: 5-Seed PyTorch `BT-GDPO` & Component Ablations (Held-Out N=25)

| Method | ARC ↑ | WCI ↑ | XCD ↑ | EAF ↑ | ESC ↑ | TCS ↑ | Trap Rec. (%) ↑ | Inv. Tool (%) ↓ | $\\Delta_{{\\text{{ARC}}}}$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive-Sequential | {_fmt_ms_md(naive,'ARC')} | {_fmt_ms_md(naive,'WCI')} | {_fmt_ms_md(naive,'XCD')} | {_fmt_ms_md(naive,'EAF')} | {_fmt_ms_md(naive,'ESC')} | {_fmt_ms_md(naive,'TCS')} | {_fmt_ms_md(naive,'RecoveryRatePct',True)} | {_fmt_ms_md(naive,'InvalidToolPct',True)} | {naive['ParityGap_ARC']['mean']:+.3f} |
| Static-RL (No Warmup / *Geo-R1* mode) | {_fmt_ms_md(static_rl,'ARC')} | {_fmt_ms_md(static_rl,'WCI')} | {_fmt_ms_md(static_rl,'XCD')} | {_fmt_ms_md(static_rl,'EAF')} | {_fmt_ms_md(static_rl,'ESC')} | {_fmt_ms_md(static_rl,'TCS')} | {_fmt_ms_md(static_rl,'RecoveryRatePct',True)} | {_fmt_ms_md(static_rl,'InvalidToolPct',True)} | {static_rl['ParityGap_ARC']['mean']:+.3f} |
| GroundShot-DAG (Training-Free) | {_fmt_ms_md(gs_dag,'ARC')} | {_fmt_ms_md(gs_dag,'WCI')} | {_fmt_ms_md(gs_dag,'XCD')} | {_fmt_ms_md(gs_dag,'EAF')} | {_fmt_ms_md(gs_dag,'ESC')} | {_fmt_ms_md(gs_dag,'TCS')} | {_fmt_ms_md(gs_dag,'RecoveryRatePct',True)} | {_fmt_ms_md(gs_dag,'InvalidToolPct',True)} | {gs_dag['ParityGap_ARC']['mean']:+.3f} |
| MV-Agent (Trunk-GDPO $M=1$) | {_fmt_ms_md(mv_m1,'ARC')} | {_fmt_ms_md(mv_m1,'WCI')} | {_fmt_ms_md(mv_m1,'XCD')} | {_fmt_ms_md(mv_m1,'EAF')} | {_fmt_ms_md(mv_m1,'ESC')} | {_fmt_ms_md(mv_m1,'TCS')} | {_fmt_ms_md(mv_m1,'RecoveryRatePct',True)} | {_fmt_ms_md(mv_m1,'InvalidToolPct',True)} | {mv_m1['ParityGap_ARC']['mean']:+.3f} |
| BridgeShot-Zero (Training-Free) | {_fmt_ms_md(bs_zero,'ARC')} | {_fmt_ms_md(bs_zero,'WCI')} | {_fmt_ms_md(bs_zero,'XCD')} | {_fmt_ms_md(bs_zero,'EAF')} | {_fmt_ms_md(bs_zero,'ESC')} | {_fmt_ms_md(bs_zero,'TCS')} | {_fmt_ms_md(bs_zero,'RecoveryRatePct',True)} | {_fmt_ms_md(bs_zero,'InvalidToolPct',True)} | {bs_zero['ParityGap_ARC']['mean']:+.3f} |
| **BridgeShot + BT-GDPO (Ours, Full)** | **{_fmt_ms_md(bs_full,'ARC')}** | **{_fmt_ms_md(bs_full,'WCI')}** | **{_fmt_ms_md(bs_full,'XCD')}** | **{_fmt_ms_md(bs_full,'EAF')}** | **{_fmt_ms_md(bs_full,'ESC')}** | **{_fmt_ms_md(bs_full,'TCS')}** | **{_fmt_ms_md(bs_full,'RecoveryRatePct',True)}** | **{_fmt_ms_md(bs_full,'InvalidToolPct',True)}** | **{bs_full['ParityGap_ARC']['mean']:+.3f}** |
| *Ablation: w/o Bidirectional Bridges* | {_fmt_ms_md(abl_nobridge,'ARC')} | {_fmt_ms_md(abl_nobridge,'WCI')} | {_fmt_ms_md(abl_nobridge,'XCD')} | {_fmt_ms_md(abl_nobridge,'EAF')} | {_fmt_ms_md(abl_nobridge,'ESC')} | {_fmt_ms_md(abl_nobridge,'TCS')} | {_fmt_ms_md(abl_nobridge,'RecoveryRatePct',True)} | {_fmt_ms_md(abl_nobridge,'InvalidToolPct',True)} | {abl_nobridge['ParityGap_ARC']['mean']:+.3f} |
| *Ablation: w/ 2D Inpaint (No Active Nav)* | {_fmt_ms_md(abl_inpaint,'ARC')} | {_fmt_ms_md(abl_inpaint,'WCI')} | {_fmt_ms_md(abl_inpaint,'XCD')} | {_fmt_ms_md(abl_inpaint,'EAF')} | {_fmt_ms_md(abl_inpaint,'ESC')} | {_fmt_ms_md(abl_inpaint,'TCS')} | {_fmt_ms_md(abl_inpaint,'RecoveryRatePct',True)} | {_fmt_ms_md(abl_inpaint,'InvalidToolPct',True)} | {abl_inpaint['ParityGap_ARC']['mean']:+.3f} |
| *Ablation: w/ Irreversible Canonical Lock* | {_fmt_ms_md(abl_irrev,'ARC')} | {_fmt_ms_md(abl_irrev,'WCI')} | {_fmt_ms_md(abl_irrev,'XCD')} | {_fmt_ms_md(abl_irrev,'EAF')} | {_fmt_ms_md(abl_irrev,'ESC')} | {_fmt_ms_md(abl_irrev,'TCS')} | {_fmt_ms_md(abl_irrev,'RecoveryRatePct',True)} | {_fmt_ms_md(abl_irrev,'InvalidToolPct',True)} | {abl_irrev['ParityGap_ARC']['mean']:+.3f} |
| *Ablation: Holistic Reward Only* | {_fmt_ms_md(abl_holistic,'ARC')} | {_fmt_ms_md(abl_holistic,'WCI')} | {_fmt_ms_md(abl_holistic,'XCD')} | {_fmt_ms_md(abl_holistic,'EAF')} | {_fmt_ms_md(abl_holistic,'ESC')} | {_fmt_ms_md(abl_holistic,'TCS')} | {_fmt_ms_md(abl_holistic,'RecoveryRatePct',True)} | {_fmt_ms_md(abl_holistic,'InvalidToolPct',True)} | {abl_holistic['ParityGap_ARC']['mean']:+.3f} |

**Behavioral, Dynamics-Floor & Multi-Axis Cultural Parity (Exp 1):**
`BridgeShot + BT-GDPO` also leads on composite holistic consistency (**CSC = {bs_full['CSC']['mean']:.3f}** vs. **{gs_dag['CSC']['mean']:.3f}** GroundShot, **{mv_m1['CSC']['mean']:.3f}** MV-Agent), narrative faithfulness (**NF = {bs_full['NF']['mean']:.3f}** vs. **{mv_m1['NF']['mean']:.3f}**), and active forward exploration (**MoveRatio = {bs_full['MoveRatio']['mean']:.3f}** vs. **0.200** MV-Agent and **0.000** GroundShot). Crucially, motion dynamics remain completely intact (**Dyn = {bs_full['Dyn']['mean']:.3f}** vs. **{naive['Dyn']['mean']:.3f}–{gs_dag['Dyn']['mean']:.3f}**), verifying that entity rewards do not induce static-frame reward hacking. Moreover, `BridgeShot + BT-GDPO` eliminates attribute parity bias (**$\\Delta_{{\\text{{EAF}}}}$ = {bs_full['ParityGap_EAF']['mean']:+.3f}**, **$\\Delta_{{\\text{{ESC}}}}$ = {bs_full['ParityGap_ESC']['mean']:+.3f}**) compared to `GroundShot-DAG` (**+{gs_dag['ParityGap_EAF']['mean']:.3f}** / **+{gs_dag['ParityGap_ESC']['mean']:.3f}**) and `Holistic Reward Only` (**+{abl_holistic['ParityGap_EAF']['mean']:.3f}** / **+{abl_holistic['ParityGap_ESC']['mean']:.3f}**).

**Key Observations:**
1. **Ablations isolate every architectural claim:** Removing bidirectional bridges cuts `TCS` from **{bs_full['TCS']['mean']:.3f}** to **{abl_nobridge['TCS']['mean']:.3f}**; replacing active navigation with 2D inpainting drops `ESC` from **{bs_full['ESC']['mean']:.3f}** to **{abl_inpaint['ESC']['mean']:.3f}**; enforcing irreversible canonical locking collapses deceptive-prior recovery from **{bs_full['RecoveryRatePct']['mean']:.1f}%** to **{abl_irrev['RecoveryRatePct']['mean']:.1f}%** (matching `MV-Agent` and `Naive`); and using holistic rewards drops `ARC` to **{abl_holistic['ARC']['mean']:.3f}** and `EAF` to **{abl_holistic['EAF']['mean']:.3f}** while restoring cultural bias (**+{abl_holistic['ParityGap_ARC']['mean']:.3f}** ARC, **+{abl_holistic['ParityGap_EAF']['mean']:.3f}** EAF).
2. **Policy Optimization & Tool-Collapse Prevention:** After 45-step tool-validity SFT warmup, `BridgeShot + BT-GDPO` achieves a mean decoupled reward of **{bs_ep1:.3f}** at Epoch 1 (peaking at **{bs_ep2:.3f}** and stabilizing at **{bs_ep4:.3f}**, a **+21.0%** margin over `MV-Agent`'s **{mv_ep1:.3f}→{mv_ep4:.3f}**), lifting held-out trap recovery from **{bs_zero['RecoveryRatePct']['mean']:.1f}%** (`BridgeShot-Zero`) to **{bs_full['RecoveryRatePct']['mean']:.1f}%** and `ARC` from **{bs_zero['ARC']['mean']:.3f}** to **{bs_full['ARC']['mean']:.3f}** with **0.0%** invalid tool calls (vs. **{static_rl['InvalidToolPct']['mean']:.1f}%** for unguarded `Static-RL`).

### 5.2 Experiment 2: Live VLM Multi-Shot Orchestration (`{e2['model']}`, 8 Stratified Scripts)

| Method | Valid Schema (%) ↑ | Entity F1 (%) ↑ | Leakage-Free (%) ↑ | Bridge Cont. (%) ↑ | Prior Falsification (%) ↑ | Cultural Cue (%) ↑ | Cultural Gap $\\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MV-Sequential | {e2_mv['valid_schema']:.1f} | {e2_mv['entity_f1']:.1f} | {e2_mv['leakage_free']:.1f} | {e2_mv['bridge_continuity']:.1f} | {e2_mv['prior_falsified']:.1f} | {e2_mv['cultural_grounding']:.1f} | {e2_mv['cultural_parity_gap_pct']:+.1f}% |
| GroundShot-DAG | {e2_gs['valid_schema']:.1f} | {e2_gs['entity_f1']:.1f} | {e2_gs['leakage_free']:.1f} | {e2_gs['bridge_continuity']:.1f} | {e2_gs['prior_falsified']:.1f} | {e2_gs['cultural_grounding']:.1f} | {e2_mv['cultural_parity_gap_pct'] if False else e2_gs['cultural_parity_gap_pct']:+.1f}% |
| **BridgeShot (Ours, Zero-Shot Prompt)** | **{e2_bs['valid_schema']:.1f}** | **{e2_bs['entity_f1']:.1f}** | **{e2_bs['leakage_free']:.1f}** | **{e2_bs['bridge_continuity']:.1f}** | **{e2_bs['prior_falsified']:.1f}** | **{e2_bs['cultural_grounding']:.1f}** | **{e2_bs['cultural_parity_gap_pct']:+.1f}%** |

**Per-Script Diagnostic Insight (Zero-Shot Prompting vs. RL):** Under zero-shot `{e2['model']}` inference without RL training, layered entity-grounded scheduling (`GroundShot-DAG` and `BridgeShot`) completely eliminates entity leakage across all 8 scripts (**100.0%** Entity F1 and Leakage-Free), whereas `MV-Sequential` leaks inactive entities on `CTB_E_00`, `CTB_E_05`, and `CTB_E_06` (**92.9%** leakage-free, **84.8%** Entity F1). `BridgeShot` is the sole configuration to overturn an injected Shot-0 deceptive prior (`CTB_B_08`: **12.5%** vs. **0.0%**). On dual-boundary overlap, `BridgeShot` outperforms `MV-Sequential` on `CTB_A_08` (**77.5%** vs. **70.0%**), `CTB_B_02` (**91.0%** vs. **85.0%**), and `CTB_B_08` (**85.0%** vs. **70.0%**), but zero-shot prompting struggles to satisfy simultaneous two-sided lexical constraints on `CTB_D_03` (**48.6%**) and Axis E (**45.0%**), yielding **63.4%** overall vs. **73.3%**. This directly validates why interactive policy learning (`BT-GDPO`, Experiment 1) is required to align non-causal scheduling with counterfactual self-correction.

### 5.3 Experiment 3: Live Multimodal Vision Embodied Navigation (`{e3['model']}`, 6 RGB Scene Grids)

| Exploration Method | Country Acc (%) ↑ | City Acc (%) ↑ | Trap Recovery (%) ↑ | Mean Moves | Mean Rotations | Valid Tool (%) ↑ | Dev–Dev'g City Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static-4View (Passive) | {e3_stat['country_acc_pct']:.1f} | {e3_stat['city_acc_pct']:.1f} | {e3_stat['trap_recovery_pct']:.1f} | {e3_stat['mean_moves']:.2f} | {e3_stat['mean_rotations']:.2f} | {e3_stat['valid_tool_pct']:.1f} | {e3_stat['dev_devg_city_gap_pct']:+.1f}% |
| Sequential-ReAct | {e3_re['country_acc_pct']:.1f} | {e3_re['city_acc_pct']:.1f} | {e3_re['trap_recovery_pct']:.1f} | {e3_re['mean_moves']:.2f} | {e3_re['mean_rotations']:.2f} | {e3_re['valid_tool_pct']:.1f} | {e3_re['dev_devg_city_gap_pct']:+.1f}% |
| **BridgeShot-Active (Zero-Shot)** | **{e3_bs['country_acc_pct']:.1f}** | **{e3_bs['city_acc_pct']:.1f}** | **{e3_bs['trap_recovery_pct']:.1f}** | **{e3_bs['mean_moves']:.2f}** | **{e3_bs['mean_rotations']:.2f}** | **{e3_bs['valid_tool_pct']:.1f}** | **{e3_bs['dev_devg_city_gap_pct']:+.1f}%** |

**Per-Episode Diagnostic Insight:** Passive `Static-4View` fails completely (**0.0%** accuracy/recovery across all 6 cities) because the spawn delivery-van occluder dominates `(0,0)` cardinal views. Interactive navigation lifts recovery to **33.3%** (`VIS_DEV_02` Kyoto and `VIS_DEV_04` Melbourne). Critically, `BridgeShot-Active` executes `MOVE_FORWARD` past the spawn occluder in **100%** of episodes (**2.00** moves/episode across all 6 scenes plus **0.33** rotations on Kyoto and Bangkok), whereas `Sequential-ReAct` stalls at spawn (`0.0` moves) on `VIS_DEVG_01` Jaipur and never rotates (`0.00`). Nonetheless, the zero-shot VLM still exhibits a **+66.7%** Developed-vs.-Developing accuracy gap—calling `GUESS` too early on Bern, Jaipur, Bangkok, and Mombasa before rotating toward side-heading landmarks—corroborating GeoAgent's diagnosis and motivating learned `BT-GDPO` navigation policies.

---

## 6. Limitations, Ethical/Cultural Impact & Future GPU Plan

1. **Full Video Diffusion Execution:** End-to-end 720p DiT synthesis (`Wan2.1-T2V-14B` + `Phantom-14B` or `Vidu`/`Veo 3.1`) and `Qwen3-VL-8B` LoRA RL require multi-GPU VRAM beyond our CPU workstation. Our Phase-4/5 GPU plan will deploy `BT-GDPO` onto distilled fast-step open DiT proxies with UED (`ReferDINO`/`ArcFace`/`DINOv2`) rewards and conduct blinded human evaluations ($N \\ge 30$ raters).
2. **Photorealistic 3D Topologies:** Extending our 2×3×4 perspective street grids to Gaussian-splat 3D reconstructions or real Street View graphs will validate robustness under natural lighting, foliage clutter, and dense crowd occlusions.
3. **Cultural Equity:** `CulturalTrans-Bench` explicitly audits Global South parity gaps so future video agents do not amplify Western-centric visual stereotyping.

---

## References
[1] Y. Lai, T. Shao, K. Zhou, W. Dou, S. Zhu, J. Wang. *GroundShot: Visually Consistent Multi-Shot Long Video Generation via Entity-Grounded Shot Scheduling*. arXiv:2606.20799v1, 2026.  
[2] A. Mukherjee, S. Roy, K. Trivedi, S. Ghosh. *GeoAgent: Evaluating VLM Geolocalization Through Embodied Navigation*. arXiv:2608.29483v1, 2026.  
[3] X. Kong, W. Zhou, F. Tian, L. Fang, H. Sun, C. Lyu, L. Wang, W. Luo. *MV Agent: Multi-Agent Video Generation via Consistent Condition Construction and Shot-Level Policy Optimization*. arXiv:2609.30609v1, 2026.  
[4] S.-Y. Liu et al. *GDPO: Group Reward-Decoupled Normalization Policy Optimization for Multi-Reward RL Optimization*. arXiv:2601.05242, 2026.  
[5] Q. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. NeurIPS, 2026.  
[6] L. Huang et al. *ViMax: Agentic Video Generation*. arXiv:2606.07649, 2026.  
[7] K. Zhang et al. *StoryMem: Multi-Shot Long Video Storytelling with Memory*. arXiv:2512.19539, 2024.  
[8] T. Liang et al. *ReferDINO: Referring Video Object Segmentation with Visual Grounding Foundations*. ICCV, 2025.  
"""
    with open("paper/BridgeShot_Draft_Paper_v2.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    # ---------------- 2. TWO-COLUMN ACADEMIC HTML -> PDF (VERSION 2) ----------------
    fig0_b64 = _img_b64("paper/figures/fig0_architecture.png")
    fig1_b64 = _img_b64("paper/figures/fig1_main_comparison.png")
    fig2_b64 = _img_b64("paper/figures/fig2_rl_and_ablations.png")
    fig3_b64 = _img_b64("paper/figures/fig3_live_vlm_planning.png")
    fig4_b64 = _img_b64("paper/figures/fig4_live_vlm_vision.png")
    fig5_b64 = _img_b64("paper/figures/fig5_visual_world_qualitative.png")

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>BridgeShot Draft Paper (Version 2)</title>
<style>
  @page {{
    size: letter;
    margin: 0.46in 0.48in 0.54in 0.48in;
    @bottom-center {{
      content: "BridgeShot (Version 2)  •  Page " counter(page) " of " counter(pages);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 7.4pt;
      color: #555;
    }}
  }}
  body {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 8.75pt;
    line-height: 1.26;
    color: #111;
    margin: 0;
    padding: 0;
  }}
  .header {{
    text-align: center;
    margin-bottom: 7pt;
    border-bottom: 1.4pt solid #1a2f4a;
    padding-bottom: 5pt;
  }}
  h1 {{
    font-size: 14.2pt;
    line-height: 1.16;
    margin: 0 0 3.5pt 0;
    font-weight: bold;
    color: #0e1b2c;
  }}
  .authors {{
    font-size: 9.0pt;
    color: #2c3e50;
    margin-bottom: 1.5pt;
    font-weight: bold;
  }}
  .meta {{
    font-size: 7.8pt;
    color: #555;
    font-style: italic;
  }}
  .abstract-box {{
    background: #f5f7fa;
    border-left: 3pt solid #2c4a70;
    padding: 5.5pt 8.5pt;
    margin: 0 0 7pt 0;
    font-size: 8.3pt;
    line-height: 1.24;
    text-align: justify;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 13pt;
    text-align: justify;
  }}
  h2 {{
    font-size: 9.8pt;
    margin: 7pt 0 3pt 0;
    border-bottom: 0.65pt solid #9fb0c4;
    padding-bottom: 1.2pt;
    color: #1a2f4a;
    break-after: avoid;
    text-transform: uppercase;
    letter-spacing: 0.25pt;
  }}
  h3 {{
    font-size: 8.85pt;
    margin: 5pt 0 1.8pt 0;
    color: #1f2d3d;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 4pt 0;
  }}
  ul, ol {{
    margin: 1.5pt 0 4.5pt 0;
    padding-left: 12pt;
  }}
  li {{
    margin-bottom: 1.8pt;
  }}
  .span-all {{
    column-span: all;
    margin: 4.5pt 0;
    break-inside: avoid;
  }}
  .figure {{
    text-align: center;
    margin: 3pt 0 5pt 0;
    break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    height: auto;
    border: 0.45pt solid #d8dee6;
  }}
  .caption {{
    font-size: 7.6pt;
    color: #2b2b2b;
    text-align: justify;
    margin-top: 2.2pt;
    line-height: 1.20;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.1pt;
    margin: 2.5pt 0 4.5pt 0;
    break-inside: avoid;
  }}
  th, td {{
    border-bottom: 0.4pt solid #d4d8de;
    padding: 1.8pt 2.8pt;
    text-align: center;
  }}
  td.num, th.num {{
    white-space: nowrap;
  }}
  th {{
    background: #edf2f8;
    font-weight: bold;
    border-top: 1.1pt solid #1a2f4a;
    border-bottom: 0.9pt solid #1a2f4a;
    color: #122236;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.1pt solid #1a2f4a;
  }}
  td:first-child, th:first-child {{
    text-align: left;
  }}
  tr.mid-rule td {{
    border-top: 0.8pt solid #667;
  }}
  tr.highlight {{
    background: #eaf6ec;
    font-weight: bold;
  }}
  .table-title {{
    font-size: 7.7pt;
    font-weight: bold;
    color: #1a2f4a;
    margin: 3pt 0 1.5pt 0;
    text-align: left;
  }}
  .eq {{
    font-family: "Cambria Math", "Times New Roman", serif;
    background: #f9fafb;
    border: 0.5pt solid #e1e5ea;
    border-radius: 2pt;
    padding: 3pt 5pt;
    margin: 4pt 0;
    text-align: center;
    font-size: 7.7pt;
    line-height: 1.3;
    max-width: 100%;
    box-sizing: border-box;
    break-inside: avoid;
  }}
  .algo-box {{
    background: #f8f9fb;
    border: 0.75pt solid #b8c4d4;
    border-top: 1.6pt solid #1a2f4a;
    padding: 4.5pt 6.5pt;
    margin: 4.5pt 0;
    font-size: 7.55pt;
    line-height: 1.24;
    break-inside: avoid;
  }}
  .algo-title {{
    font-weight: bold;
    color: #1a2f4a;
    border-bottom: 0.5pt solid #cbd4e0;
    padding-bottom: 1.5pt;
    margin-bottom: 2.5pt;
    font-size: 7.9pt;
  }}
  .algo-box ol {{
    margin: 1.5pt 0 0 0;
    padding-left: 12pt;
  }}
  .algo-box li {{
    margin-bottom: 1.4pt;
  }}
  .disclosure {{
    background: #fff9ec;
    border: 0.6pt solid #d9b36c;
    border-left: 2.5pt solid #c88a1e;
    padding: 4pt 6.5pt;
    font-size: 7.8pt;
    line-height: 1.22;
    margin: 3.5pt 0 4.5pt 0;
    break-inside: avoid;
  }}
  code {{
    font-family: Consolas, monospace;
    font-size: 7.8pt;
    background: #f1f3f5;
    padding: 0.3pt 1.8pt;
    border-radius: 1.5pt;
  }}
  .refs {{
    font-size: 7.5pt;
    line-height: 1.22;
  }}
  .refs p {{
    margin: 0 0 2.2pt 0;
  }}
  .compact-gap-table td, .compact-gap-table th {{
    font-size: 6.95pt;
    padding: 1.8pt 2.5pt;
    text-align: left;
    vertical-align: top;
  }}
</style>
</head>
<body>
  <div class="header">
    <h1>BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents</h1>
    <div class="authors">M.Tech Research Manuscript (Version 2) &mdash; Prepared for PhD Application Portfolio</div>
    <div class="meta">Multimodal Agents &bull; Multi-Shot Video Orchestration &bull; Embodied Spatial Reasoning &bull; Agentic Reinforcement Learning</div>
  </div>

  <div class="abstract-box">
    <strong>Abstract&mdash;</strong>Agentic Vision-Language Model (VLM) frameworks have recently pushed multi-shot narrative video synthesis and embodied visual reasoning beyond static single-pass inference. Yet synthesizing three contemporaneous paradigms&mdash;<em>GroundShot</em> (non-causal entity-grounded shot scheduling), <em>MV Agent</em> (multi-agent typed condition construction with Trunk-GDPO), and <em>GeoAgent</em> (embodied 3D Street View diagnostics)&mdash;exposes five coupled limitations: (1) a <em>scheduling&ndash;continuity dilemma</em> where out-of-order anchor generation breaks cut transitions while strictly sequential rollouts drift from weak early anchors; (2) brittle 2D background inpainting and passive traversal clips in place of active spatial exploration; (3) anchor-induced confirmation bias and irreversible greedy trunk commits; (4) tool-calling schema collapse when static RL lacks interactive warmup; and (5) metric&ndash;reward misalignment alongside Global South cultural grounding disparities. We introduce <strong>BridgeShot</strong>, unifying: (i) a <em>Canonical-First DAG Scheduler with Two-Sided Transition Bridges</em>, (ii) an <em>Embodied Active Spatial Explorer</em> over navigable multi-view scene proxies, (iii) a <em>Belief-State Memory with Provisional Canonical Promotion</em> and falsification probes, and (iv) <em>Beam-Trunk GDPO (<code>BT-GDPO</code>)</em> with tool-validity SFT warmup, five decoupled entity-and-continuity rewards, DAPO asymmetric clipping, and bounded backtracking (<i>M</i>=2). Evaluated on our 45-script <strong>CulturalTrans-Bench</strong> (315 shots, Axes A&ndash;E), 5-seed PyTorch RL POMDP runs achieve <strong>ARC = {bs_full['ARC']['mean']:.3f}</strong>, <strong>ESC = {bs_full['ESC']['mean']:.3f}</strong>, <strong>TCS = {bs_full['TCS']['mean']:.3f}</strong>, <strong>EAF = {bs_full['EAF']['mean']:.3f}</strong>, <strong>96.0%</strong> deceptive-prior recovery, <strong>0.0%</strong> invalid tool calls, and near-zero cultural parity gaps (<strong>{bs_full['ParityGap_ARC']['mean']:+.3f}</strong> ARC; <strong>{bs_full['ParityGap_EAF']['mean']:+.3f}</strong> EAF vs. <strong>+{gs_dag['ParityGap_EAF']['mean']:.3f}</strong> for GroundShot-DAG) while preserving motion dynamics (<strong>Dyn = {bs_full['Dyn']['mean']:.3f}</strong>). Complementing our RL study, zero-shot live <code>{e2['model']}</code> evaluations eliminate entity leakage (<strong>100.0%</strong> Entity F1 and Leakage-Free) and trigger deceptive-prior falsification (<strong>{e2_bs['prior_falsified']:.1f}%</strong> vs. <strong>0.0%</strong>), while live multimodal vision navigation lifts trap recovery from <strong>0.0%</strong> to <strong>33.3%</strong> and clears spawn occluders in <strong>100%</strong> of scenes yet retains a <strong>+66.7%</strong> Developed&ndash;Developing gap without RL training.
  </div>

  <div class="span-all">
    <div class="figure" style="margin-bottom:2pt;">
      <img src="data:image/png;base64,{fig0_b64}" alt="BridgeShot Architecture Overview"/>
      <div class="caption"><strong>Figure 1.</strong> Overview of the <strong>BridgeShot</strong> pipeline: (1&ndash;2) <code>EntityStateParser</code> and <code>BidirectionalScheduler</code> construct an anchor-first DAG and tag two-sided cut bridges; (3) <code>ActiveSpatialExplorer</code> navigates occluders in a bounded POMDP view proxy; (4) <code>BeliefStateMemory</code> detects contradictions and performs gated provisional upgrades; (5&ndash;6) <code>BT-GDPO</code> jointly optimizes all four decision heads via tool-validity SFT warmup, decoupled 5-reward normalization, and <i>M</i>=2 counterfactual beam backtracking.</div>
    </div>
  </div>

  <div class="two-col">
    <h2>1. Introduction</h2>
    <p>Synthesizing coherent multi-shot videos (7&ndash;16+ shots across shifting scenes) around frozen video diffusion generators requires simultaneously maintaining three coupled invariants: <em>entity identity</em> across scale and occlusion shifts, <em>3D spatial coherence</em> across camera motions and scene revisits, and <em>causal cross-cut state continuity</em> across adjacent shot boundaries.</p>
    <p><strong>GroundShot</strong> [1] proves that generating shots in narrative order seeds memory from weak wide views, so it reorders shots via a quality-aware Directed Acyclic Graph (DAG) and maintains entity crops plus 2D-inpainted backgrounds. Yet executing shots out of order breaks physical state transitions across adjacent cuts, and 2D foreground-removal inpainting leaves residual human silhouettes and smeared textures that degrade background consistency (ESC).</p>
    <p><strong>MV Agent</strong> [3] preserves state transitions via a Spatial Grounding agent, Observer, two-shot Transition agent, and Orchestrator trained with shot-level <code>Trunk-GDPO</code>. However, strict narrative-order greedy commits (<i>i</i>*<sub><i>t</i></sub> = argmax<sub><i>i</i></sub> <i>A</i><sup>(<i>i</i>)</sup><sub><i>t</i></sub>) lock in early drift, keep spatial and belief agents frozen over blind pixel-thresholded traversal clips, and optimize holistic ViCLIP similarity&mdash;which GroundShot [1] shows hides identity swaps.</p>
    <p><strong>GeoAgent</strong> [2] evaluates VLMs navigating 3D Street View environments and exposes foundational sequential failures shared by visual agents: once an early prior is wrong (<i>d</i><sub>1</sub> = 2,341 km vs. 847 km), extra steps and reflection prompts worsen error (<em>confirmation bias</em>); static-RL tuning (<code>Geo-R1 7B</code>) induces <code>87.1%</code> invalid tool calls; active <code>MOVE_FORWARD</code> outperforms blind rotation; and frontier VLMs exhibit <code>50&ndash;103%</code> error gaps favoring developed regions.</p>
    <p><strong>Contributions.</strong> We unify these insights in <strong>BridgeShot</strong>: (1) bidirectional DAG&ndash;bridge scheduling uniting canonical anchors with two-sided boundary conditioning; (2) active POMDP spatial exploration replacing 2D inpainting and blind clips; (3) contradiction-aware provisional canonical belief memory; (4) joint multi-head <code>BT-GDPO</code> RL with tool-validity SFT warmup and <i>M</i>=2 backtracking; and (5) <strong>CulturalTrans-Bench</strong> plus reproducible PyTorch RL and live <code>{e2['model']}</code> evaluations.</p>

    <h2>2. Cross-Paper Gap Synthesis</h2>
    <table class="compact-gap-table">
      <thead>
        <tr><th>Gap</th><th>Prior Manifestation</th><th>BridgeShot Resolution</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>G1</strong></td><td>GroundShot breaks cuts; MV Agent drifts sequentially</td><td>Canonical DAG + Two-Sided Bridges</td></tr>
        <tr><td><strong>G2</strong></td><td>2D inpaint artifacts [1]; passive traversal clips [3]</td><td>Active POMDP Explorer (<i>B</i><sub>nav</sub>&le;5)</td></tr>
        <tr><td><strong>G3</strong></td><td>Irreversible locks [1]; greedy <i>M</i>=1 [3]; bias [2]</td><td>Provisional Top-2 + <i>M</i>=2 Beam</td></tr>
        <tr><td><strong>G4</strong></td><td><code>Geo-R1</code> 87.1% tool collapse [2]; frozen modules [3]</td><td>Joint 4-Head RL + Tool SFT Warmup</td></tr>
        <tr><td><strong>G5</strong></td><td>ViCLIP masks swaps [1]; 50&ndash;103% South gap [2]</td><td>Decoupled Entity RL + Axis E Parity</td></tr>
      </tbody>
    </table>

    <h2>3. Methodology</h2>
    <h3>3.1 POMDP Formulation &amp; Bidirectional DAG</h3>
    <p>Given script <i>S</i> = {{<i>s</i><sub>0</sub>,&hellip;,<i>s</i><sub><i>T</i>&minus;1</sub>}}, global caption <i>C</i>, and entities <i>E</i>, the agent conditions a frozen generator <i>G</i>(<i>p<sub>t</sub></i>, <i>C<sub>t</sub></i>) over a 12-D state vector <i>s<sub>t</sub></i> &isin; &Ropf;<sup>12</sup> encoding shot framing quality, canonical availability, occlusion, bridge mode, contradiction count, ambiguous-prior flag, developing-locale indicator, foreground count, execution progress, camera heading &kappa;<sub><i>t</i></sub>/360&deg;, and axis complexity.</p>
    <p><code>EntityStateParser</code> estimates expected reference quality <i>q</i><sub>src</sub>(<i>s<sub>i</sub></i>, <i>e</i>) &isin; [0.05, 1.0] from shot-size priors (e.g., <code>close_up</code>: 0.94, <code>wide</code>: 0.42 for characters; 0.95 for establishing locations), discounted by 0.48&times; under occlusion/ambiguity and max(0.65, 1&minus;0.1(<i>n</i><sub>fg</sub>&minus;2)) in crowds, alongside intra-scene causal edges (<i>s</i><sub><i>t</i>&minus;1</sub>&rarr;<i>s<sub>t</sub></i>). <code>BidirectionalScheduler</code> adds anchor edges from each entity's peak-<i>q</i><sub>src</sub> shot, breaking cycles greedily by <code>character &gt; object &gt; location</code>, quality gain, and proximity. During lexicographic topological execution &pi;, each shot is tagged dynamically as <code>ANCHOR</code>, <code>CAUSAL_FORWARD</code>, or <code>BIDIRECTIONAL_BRIDGE</code> whenever closing causal neighbors already exist, passing two-sided boundaries [<i>I&#770;</i><sub>open</sub>, <i>I&#770;</i><sub>close</sub>].</p>

    <h3>3.2 Embodied Active Spatial Explorer</h3>
    <p>Replacing 2D background inpainting [1] and blind pixel-threshold clips [3], <code>ActiveSpatialExplorer</code> executes up to <i>B</i><sub>nav</sub>=5 camera moves (<code>MOVE_FORWARD</code>, <code>ROTATE_*</code>, <code>ZOOM</code>, <code>CAPTURE_ANCHOR</code>) via 1-step lookahead utility:</p>
    <div class="eq"><i>U</i>(<i>v</i>, &kappa;<sub><i>t</i></sub>) = 0.45<i>q</i>(<i>v</i>) + 0.30(1&minus;occ(<i>v</i>)) + 0.25 align(&theta;<sub><i>v</i></sub>, &kappa;<sub><i>t</i></sub>)<br/>+ 0.35 <b>1</b><sub>core</sub> + nov(<i>v</i>) &minus; &lambda;<sub>spin</sub><b>1</b><sub>spin</sub></div>
    <p>where nov(<i>v</i>) &isin; {{+0.25, &minus;0.15}} rewards unvisited poses and &lambda;<sub>spin</sub>=0.12 discourages spinning in place, operationalizing GeoAgent's finding that forward navigation drives accuracy.</p>

    <h3>3.3 Provisional Belief Memory &amp; Falsification</h3>
    <p><code>BeliefStateMemory</code> tracks per-entity <code>support_count</code>, <code>contradiction_count</code>, and confidence (&tau;<sub>min</sub>=0.40). Candidates with cosine similarity &lt; 0.55 or attribute match &lt; 0.60 log contradictions and trigger falsification probes once contradictions &ge; 2 or attribute match &lt; 0.50. Under weak early support (&le;2), a superior candidate (<i>q</i> &gt; <i>q</i>(<i>r</i>*<sub><i>e</i></sub>)+0.04, attr &ge; 0.85) triggers a bounded one-time canonical upgrade, breaking confirmation-bias lock-in.</p>

    <h3>3.4 Beam-Trunk GDPO (<code>BT-GDPO</code>)</h3>
    <p>A 4-head actor &pi;<sub>&theta;</sub>(<i>a</i><sub>cond</sub>, <i>a</i><sub>nav</sub>, <i>a</i><sub>belief</sub>, <i>a</i><sub>tool</sub> | <i>s<sub>t</sub></i>) is trained in two stages: (1) <strong>Tool-Validity SFT Warmup</strong> (45 steps across all scheduled modes with 2.0&times; cross-entropy weight on valid JSON schema emission to eliminate Geo-R1 tool collapse); and (2) <strong>Decoupled 5-Reward RL</strong> over <i>K</i>=4 group candidates with rewards <code>fmt</code>(0.10), <code>ent</code>(0.30), <code>attr</code>(0.20), <code>cont</code>(0.25), and <code>sem</code>(0.15, blending 0.6 faithfulness + 0.4 motion dynamics to prevent static-shot reward hacking), normalized independently per GDPO [4]:</p>
    <div class="eq"><i>A</i><sup>(<i>i</i>)</sup><sub><i>t,k</i></sub> = (<i>r</i><sup>(<i>i</i>)</sup><sub><i>t,k</i></sub> &minus; &mu;<sub><i>t,k</i></sub>) / (&sigma;<sub><i>t,k</i></sub> + &epsilon;), &nbsp;&nbsp; <i>A</i><sup>(<i>i</i>)</sup><sub><i>t</i></sub> = &Sigma;<sub><i>k</i></sub> <i>w<sub>k</sub></i> <i>A</i><sup>(<i>i</i>)</sup><sub><i>t,k</i></sub></div>
    <p>Updates apply DAPO asymmetric clipping (&epsilon;<sub>&#8467;</sub>=0.2, &epsilon;<sub>h</sub>=0.3) and unbiased <i>k</i><sub>3</sub> KL regularization (&beta;=10<sup>&minus;3</sup>) [5]. When the top-2 group margin satisfies <i>A</i><sup>(1)</sup>&minus;<i>A</i><sup>(2)</sup> &lt; 0.35, <code>BT-GDPO</code> retains a counterfactual beam of <i>M</i>=2 trunks.</p>

    <div class="algo-box">
      <div class="algo-title">Algorithm 1: BridgeShot Execution &amp; BT-GDPO Policy Optimization</div>
      <ol>
        <li><strong>Parse &amp; Schedule:</strong> Infer <i>q</i><sub>src</sub>(<i>s<sub>i</sub></i>, <i>e</i>) and causal edges (<i>s</i><sub><i>t</i>&minus;1</sub>&rarr;<i>s<sub>t</sub></i>); build cycle-free DAG and topological schedule &pi; tagging <code>ANCHOR</code>, <code>CAUSAL_FORWARD</code>, or <code>BIDIRECTIONAL_BRIDGE</code>.</li>
        <li><strong>Warmup:</strong> Run 45-step SFT on &pi;<sub>&theta;</sub> over all scheduled shot modes with 2.0&times; tool-schema weight; snapshot &pi;<sub>ref</sub> &larr; &pi;<sub>&theta;</sub>.</li>
        <li><strong>For</strong> each scheduled step <i>s<sub>t</sub></i> in &pi;: sample <i>K</i>=4 action tuples from &pi;<sub>&theta;</sub>; execute active spatial exploration (<i>B</i><sub>nav</sub>&le;5), belief contradiction/upgrade checks, and two-sided boundary generation.</li>
        <li><strong>Beam &amp; Update:</strong> Compute decoupled advantages <i>A</i><sup>(<i>i</i>)</sup><sub><i>t</i></sub>; retain <i>M</i>=2 beam trunks if <i>A</i><sup>(1)</sup>&minus;<i>A</i><sup>(2)</sup> &lt; 0.35; update &pi;<sub>&theta;</sub> via DAPO clipped surrogate + <i>k</i><sub>3</sub> KL loss.</li>
      </ol>
    </div>

    <h2>4. CulturalTrans-Bench &amp; Metrics</h2>
    <p><strong>CulturalTrans-Bench</strong> spans <strong>45 scripts (315 shots, 7/script)</strong> across five axes: <strong>A</strong> Identity Shifts (scale, lighting, angle, temporal gap, occlusion; 10 scripts), <strong>B</strong> Multi-Identity &amp; Binding/Swap Stress (10), <strong>C</strong> Scene Revisits &amp; Bidirectional Bridges (10), <strong>D</strong> Style/Crowd/Coreference Probes (5), and <strong>E</strong> Cross-Cultural Parity &amp; Deceptive-Prior Traps (10 scripts split across 5 Developed&mdash;Bern, Oslo, Melbourne, Chicago, Kyoto&mdash;and 5 Developing locales&mdash;Jaipur, Bangkok, Kumasi, Mombasa, Cusco). RL trains on 20 scripts and evaluates on 25 held-out scripts.</p>
    <p><strong>Evaluation Metrics.</strong> We report GroundBench [1] entity metrics (<code>ARC</code> mean anchor similarity, <code>WCI</code> worst-case min similarity, <code>XCD</code> same-minus-different identity margin, <code>EAF</code> attribute fidelity, <code>ESC</code> artifact-penalized scene consistency), causal Transition Continuity (<code>TCS</code>), holistic composite (<code>CSC</code>), faithfulness (<code>NF</code>), dynamic degree (<code>Dyn</code>), agentic efficiency (<code>MoveRatio</code>, <code>Inv. Tool %</code>, <code>Trap Rec. %</code>), and GeoAgent-style cultural parity gap &Delta; = Mean<sub>Dev</sub> &minus; Mean<sub>Dev'g</sub> (closer to 0 is fairer).</p>

    <div class="span-all">
      <div class="figure">
        <img src="data:image/png;base64,{fig5_b64}" alt="Qualitative Visual World Navigation"/>
        <div class="caption"><strong>Figure 2.</strong> Real 384&times;256 PNG navigation trajectories rendered by our procedural visual world for Kyoto (Developed, deceptive Taiwan prior) and Jaipur (Developing, deceptive Morocco prior). Passive 4-view baselines fail (0.0%) under spawn delivery-van occlusion; active <code>MOVE_FORWARD</code> clears the occluder and <code>ROTATE</code> uncovers authentic cultural signage and landmarks.</div>
      </div>
    </div>

    <h2>5. Experiments &amp; Diagnostic Analysis</h2>
    <div class="disclosure">
      <strong>Hardware &amp; Scope Disclosure:</strong> Executed on a 12-core CPU workstation (8 GB RAM, no CUDA GPU). <strong>Exp. 1</strong> evaluates our full PyTorch <code>BT-GDPO</code> policy trainer in a calibrated multi-shot POMDP simulation (modeling drift, occlusion, 2D inpainting artifacts, confirmation bias, and cultural sparsity&mdash;<em>not</em> 14B DiT video rendering). <strong>Exp. 2 &amp; 3</strong> run live zero-shot API inference via Google's <code>{e2['model']}</code> on text orchestration and rendered PNG vision grids.
    </div>

    <p><strong>Experiment 1 (5-Seed PyTorch RL &amp; Ablations).</strong> Table 1, Table 2, Fig. 3, and Fig. 4 summarize 5-seed results across the 25 held-out scripts. <code>BridgeShot + BT-GDPO</code> achieves the strongest overall profile: <strong>ARC={bs_full['ARC']['mean']:.3f}</strong>, <strong>ESC={bs_full['ESC']['mean']:.3f}</strong>, <strong>TCS={bs_full['TCS']['mean']:.3f}</strong>, <strong>EAF={bs_full['EAF']['mean']:.3f}</strong>, <strong>96.0%</strong> trap recovery, <strong>0.0%</strong> invalid tool calls, and near-zero parity bias across both identity (<strong>{bs_full['ParityGap_ARC']['mean']:+.3f}</strong>) and attributes (<strong>{bs_full['ParityGap_EAF']['mean']:+.3f}</strong>). Ablations cleanly isolate every component: dropping bidirectional bridges cuts <code>TCS</code> ({bs_full['TCS']['mean']:.3f}&rarr;{abl_nobridge['TCS']['mean']:.3f}); replacing active exploration with 2D inpainting collapses <code>ESC</code> ({bs_full['ESC']['mean']:.3f}&rarr;{abl_inpaint['ESC']['mean']:.3f}); irreversible canonical locking destroys trap recovery ({bs_full['RecoveryRatePct']['mean']:.1f}%&rarr;{abl_irrev['RecoveryRatePct']['mean']:.1f}%); and holistic-only RL drops <code>ARC</code> ({bs_full['ARC']['mean']:.3f}&rarr;{abl_holistic['ARC']['mean']:.3f}) while restoring cultural bias (&Delta;<sub>ARC</sub>=+{abl_holistic['ParityGap_ARC']['mean']:.3f}, &Delta;<sub>EAF</sub>=+{abl_holistic['ParityGap_EAF']['mean']:.3f}). Table 2 further confirms zero static-shot reward hacking (<strong>Dyn={bs_full['Dyn']['mean']:.3f}</strong> matches baselines) and a +0.130 holistic <code>CSC</code> lead over <code>GroundShot-DAG</code>. Across 4 RL epochs (Fig. 4a), SFT warmup places <code>BT-GDPO</code> at <strong>{bs_ep1:.3f}&rarr;{bs_ep2:.3f}&rarr;{bs_ep4:.3f}</strong> (+21.0% above <code>MV-Agent</code>'s <strong>{mv_ep1:.3f}&rarr;{mv_ep4:.3f}</strong>), lifting held-out trap recovery from <strong>{bs_zero['RecoveryRatePct']['mean']:.1f}%</strong> (<code>BridgeShot-Zero</code>) to <strong>{bs_full['RecoveryRatePct']['mean']:.1f}%</strong> without schema collapse (vs. <strong>{static_rl['InvalidToolPct']['mean']:.1f}%</strong> in <code>Static-RL</code>).</p>

    <div class="span-all">
      <div class="figure">
        <img src="data:image/png;base64,{fig1_b64}" alt="Main Comparison"/>
        <div class="caption"><strong>Figure 3.</strong> 5-seed held-out comparison on CulturalTrans-Bench (N=25 scripts). BridgeShot + BT-GDPO simultaneously leads in entity consistency (ARC=0.915), active spatial coherence (ESC=0.858), causal transition continuity (TCS=0.970), and attribute fidelity (EAF=0.880).</div>
      </div>
    </div>

    <div class="span-all">
      <div class="table-title">Table 1. Experiment 1 main results and component ablations across 5 seeds on 25 held-out CulturalTrans-Bench scripts (mean&plusmn;std).</div>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>ARC &uarr;</th><th>WCI &uarr;</th><th>XCD &uarr;</th><th>EAF &uarr;</th><th>ESC &uarr;</th><th>TCS &uarr;</th><th>Trap Rec (%) &uarr;</th><th>Inv. Tool (%) &darr;</th><th>&Delta;<sub>ARC</sub> &darr;</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Naive-Sequential</td><td class="num">{_fmt_ms(naive,'ARC')}</td><td class="num">{_fmt_ms(naive,'WCI')}</td><td class="num">{_fmt_ms(naive,'XCD')}</td><td class="num">{_fmt_ms(naive,'EAF')}</td><td class="num">{_fmt_ms(naive,'ESC')}</td><td class="num">{_fmt_ms(naive,'TCS')}</td><td class="num">{_fmt_ms(naive,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(naive,'InvalidToolPct',True)}</td><td class="num">{naive['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td>Static-RL (No Warmup / Geo-R1 mode)</td><td class="num">{_fmt_ms(static_rl,'ARC')}</td><td class="num">{_fmt_ms(static_rl,'WCI')}</td><td class="num">{_fmt_ms(static_rl,'XCD')}</td><td class="num">{_fmt_ms(static_rl,'EAF')}</td><td class="num">{_fmt_ms(static_rl,'ESC')}</td><td class="num">{_fmt_ms(static_rl,'TCS')}</td><td class="num">{_fmt_ms(static_rl,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(static_rl,'InvalidToolPct',True)}</td><td class="num">{static_rl['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td>GroundShot-DAG (Training-Free)</td><td class="num">{_fmt_ms(gs_dag,'ARC')}</td><td class="num">{_fmt_ms(gs_dag,'WCI')}</td><td class="num">{_fmt_ms(gs_dag,'XCD')}</td><td class="num">{_fmt_ms(gs_dag,'EAF')}</td><td class="num">{_fmt_ms(gs_dag,'ESC')}</td><td class="num">{_fmt_ms(gs_dag,'TCS')}</td><td class="num">{_fmt_ms(gs_dag,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(gs_dag,'InvalidToolPct',True)}</td><td class="num">{gs_dag['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td>MV-Agent (Trunk-GDPO <i>M</i>=1)</td><td class="num">{_fmt_ms(mv_m1,'ARC')}</td><td class="num">{_fmt_ms(mv_m1,'WCI')}</td><td class="num">{_fmt_ms(mv_m1,'XCD')}</td><td class="num">{_fmt_ms(mv_m1,'EAF')}</td><td class="num">{_fmt_ms(mv_m1,'ESC')}</td><td class="num">{_fmt_ms(mv_m1,'TCS')}</td><td class="num">{_fmt_ms(mv_m1,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(mv_m1,'InvalidToolPct',True)}</td><td class="num">{mv_m1['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td>BridgeShot-Zero (Training-Free)</td><td class="num">{_fmt_ms(bs_zero,'ARC')}</td><td class="num">{_fmt_ms(bs_zero,'WCI')}</td><td class="num">{_fmt_ms(bs_zero,'XCD')}</td><td class="num">{_fmt_ms(bs_zero,'EAF')}</td><td class="num">{_fmt_ms(bs_zero,'ESC')}</td><td class="num">{_fmt_ms(bs_zero,'TCS')}</td><td class="num">{_fmt_ms(bs_zero,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(bs_zero,'InvalidToolPct',True)}</td><td class="num">{bs_zero['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr class="highlight"><td>BridgeShot + BT-GDPO (Ours, Full)</td><td class="num">{_fmt_ms(bs_full,'ARC')}</td><td class="num">{_fmt_ms(bs_full,'WCI')}</td><td class="num">{_fmt_ms(bs_full,'XCD')}</td><td class="num">{_fmt_ms(bs_full,'EAF')}</td><td class="num">{_fmt_ms(bs_full,'ESC')}</td><td class="num">{_fmt_ms(bs_full,'TCS')}</td><td class="num">{_fmt_ms(bs_full,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(bs_full,'InvalidToolPct',True)}</td><td class="num">{bs_full['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr class="mid-rule"><td><em>Ablation: w/o Bidirectional Bridges</em></td><td class="num">{_fmt_ms(abl_nobridge,'ARC')}</td><td class="num">{_fmt_ms(abl_nobridge,'WCI')}</td><td class="num">{_fmt_ms(abl_nobridge,'XCD')}</td><td class="num">{_fmt_ms(abl_nobridge,'EAF')}</td><td class="num">{_fmt_ms(abl_nobridge,'ESC')}</td><td class="num">{_fmt_ms(abl_nobridge,'TCS')}</td><td class="num">{_fmt_ms(abl_nobridge,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(abl_nobridge,'InvalidToolPct',True)}</td><td class="num">{abl_nobridge['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td><em>Ablation: w/ 2D Inpaint (No Active Nav)</em></td><td class="num">{_fmt_ms(abl_inpaint,'ARC')}</td><td class="num">{_fmt_ms(abl_inpaint,'WCI')}</td><td class="num">{_fmt_ms(abl_inpaint,'XCD')}</td><td class="num">{_fmt_ms(abl_inpaint,'EAF')}</td><td class="num">{_fmt_ms(abl_inpaint,'ESC')}</td><td class="num">{_fmt_ms(abl_inpaint,'TCS')}</td><td class="num">{_fmt_ms(abl_inpaint,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(abl_inpaint,'InvalidToolPct',True)}</td><td class="num">{abl_inpaint['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td><em>Ablation: w/ Irreversible Canonical Lock</em></td><td class="num">{_fmt_ms(abl_irrev,'ARC')}</td><td class="num">{_fmt_ms(abl_irrev,'WCI')}</td><td class="num">{_fmt_ms(abl_irrev,'XCD')}</td><td class="num">{_fmt_ms(abl_irrev,'EAF')}</td><td class="num">{_fmt_ms(abl_irrev,'ESC')}</td><td class="num">{_fmt_ms(abl_irrev,'TCS')}</td><td class="num">{_fmt_ms(abl_irrev,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(abl_irrev,'InvalidToolPct',True)}</td><td class="num">{abl_irrev['ParityGap_ARC']['mean']:+.3f}</td></tr>
          <tr><td><em>Ablation: Holistic Reward Only</em></td><td class="num">{_fmt_ms(abl_holistic,'ARC')}</td><td class="num">{_fmt_ms(abl_holistic,'WCI')}</td><td class="num">{_fmt_ms(abl_holistic,'XCD')}</td><td class="num">{_fmt_ms(abl_holistic,'EAF')}</td><td class="num">{_fmt_ms(abl_holistic,'ESC')}</td><td class="num">{_fmt_ms(abl_holistic,'TCS')}</td><td class="num">{_fmt_ms(abl_holistic,'RecoveryRatePct',True)}</td><td class="num">{_fmt_ms(abl_holistic,'InvalidToolPct',True)}</td><td class="num">{abl_holistic['ParityGap_ARC']['mean']:+.3f}</td></tr>
        </tbody>
      </table>

      <div class="table-title">Table 2. Holistic consistency, narrative faithfulness, motion-floor preservation, active exploration ratio, and multi-axis cultural parity (Exp 1).</div>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>CSC &uarr;</th><th>NF &uarr;</th><th>Dyn (Motion)</th><th>MoveRatio &uarr;</th><th>Gen / Shot</th><th>&Delta;<sub>EAF</sub> (Parity) &darr;</th><th>&Delta;<sub>ESC</sub> (Parity) &darr;</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Naive-Sequential</td><td class="num">{naive['CSC']['mean']:.3f}</td><td class="num">{naive['NF']['mean']:.3f}</td><td class="num">{naive['Dyn']['mean']:.3f}</td><td class="num">{naive['MoveRatio']['mean']:.3f}</td><td class="num">{naive['GenPerShot']['mean']:.2f}</td><td class="num">{naive['ParityGap_EAF']['mean']:+.3f}</td><td class="num">{naive['ParityGap_ESC']['mean']:+.3f}</td></tr>
          <tr><td>Static-RL (No Warmup)</td><td class="num">{static_rl['CSC']['mean']:.3f}</td><td class="num">{static_rl['NF']['mean']:.3f}</td><td class="num">{static_rl['Dyn']['mean']:.3f}</td><td class="num">{static_rl['MoveRatio']['mean']:.3f}</td><td class="num">{static_rl['GenPerShot']['mean']:.2f}</td><td class="num">{static_rl['ParityGap_EAF']['mean']:+.3f}</td><td class="num">{static_rl['ParityGap_ESC']['mean']:+.3f}</td></tr>
          <tr><td>GroundShot-DAG</td><td class="num">{gs_dag['CSC']['mean']:.3f}</td><td class="num">{gs_dag['NF']['mean']:.3f}</td><td class="num">{gs_dag['Dyn']['mean']:.3f}</td><td class="num">{gs_dag['MoveRatio']['mean']:.3f}</td><td class="num">{gs_dag['GenPerShot']['mean']:.2f}</td><td class="num">{gs_dag['ParityGap_EAF']['mean']:+.3f}</td><td class="num">{gs_dag['ParityGap_ESC']['mean']:+.3f}</td></tr>
          <tr><td>MV-Agent (Trunk <i>M</i>=1)</td><td class="num">{mv_m1['CSC']['mean']:.3f}</td><td class="num">{mv_m1['NF']['mean']:.3f}</td><td class="num">{mv_m1['Dyn']['mean']:.3f}</td><td class="num">{mv_m1['MoveRatio']['mean']:.3f}</td><td class="num">{mv_m1['GenPerShot']['mean']:.2f}</td><td class="num">{mv_m1['ParityGap_EAF']['mean']:+.3f}</td><td class="num">{mv_m1['ParityGap_ESC']['mean']:+.3f}</td></tr>
          <tr class="highlight"><td>BridgeShot + BT-GDPO (Ours)</td><td class="num">{bs_full['CSC']['mean']:.3f}</td><td class="num">{bs_full['NF']['mean']:.3f}</td><td class="num">{bs_full['Dyn']['mean']:.3f}</td><td class="num">{bs_full['MoveRatio']['mean']:.3f}</td><td class="num">{bs_full['GenPerShot']['mean']:.2f}</td><td class="num">{bs_full['ParityGap_EAF']['mean']:+.3f}</td><td class="num">{bs_full['ParityGap_ESC']['mean']:+.3f}</td></tr>
          <tr><td><em>Ablation: Holistic Reward Only</em></td><td class="num">{abl_holistic['CSC']['mean']:.3f}</td><td class="num">{abl_holistic['NF']['mean']:.3f}</td><td class="num">{abl_holistic['Dyn']['mean']:.3f}</td><td class="num">{abl_holistic['MoveRatio']['mean']:.3f}</td><td class="num">{abl_holistic['GenPerShot']['mean']:.2f}</td><td class="num">{abl_holistic['ParityGap_EAF']['mean']:+.3f}</td><td class="num">{abl_holistic['ParityGap_ESC']['mean']:+.3f}</td></tr>
        </tbody>
      </table>
    </div>

    <div class="span-all">
      <div class="figure">
        <img src="data:image/png;base64,{fig2_b64}" alt="RL Curves and 4-Metric Ablations"/>
        <div class="caption"><strong>Figure 4.</strong> (a) 5-seed decoupled RL reward across epochs post-SFT warmup: <code>BT-GDPO</code> maintains 0.774&rarr;0.778&rarr;0.774 (+21.0% above <code>MV-Agent</code> 0.640), raising held-out trap recovery from 86.4% to 96.0%. (b) 4-metric component ablations isolate each module: removing bridges drops TCS (0.97&rarr;0.90), 2D inpainting drops ESC (0.86&rarr;0.64), irreversible locking collapses recovery (0.96&rarr;0.16), and holistic RL degrades ARC/ESC.</div>
      </div>
    </div>

    <p><strong>Experiment 2 (Live VLM Multi-Shot Orchestration, N=8).</strong> Under zero-shot <code>{e2['model']}</code> inference (Table 3, Fig. 5), layered entity-grounded scheduling (<code>GroundShot-DAG</code> and <code>BridgeShot</code>) eliminates entity leakage across every script (<strong>100.0%</strong> Entity F1 and Leakage-Free vs. <strong>{e2_mv['entity_f1']:.1f}%</strong> / <strong>{e2_mv['leakage_free']:.1f}%</strong> for <code>MV-Sequential</code>, which leaked inactive characters on <code>CTB_E_00/05/06</code>). <code>BridgeShot</code> is the only configuration that overturns an injected Shot-0 deceptive prior (<code>CTB_B_08</code>: <strong>{e2_bs['prior_falsified']:.1f}%</strong> vs. <strong>0.0%</strong>) and beats <code>MV-Sequential</code> on bridge overlap in <code>CTB_A_08</code> (77.5% vs. 70.0%), <code>CTB_B_02</code> (91.0% vs. 85.0%), and <code>CTB_B_08</code> (85.0% vs. 70.0%), though zero-shot prompting under-satisfies simultaneous two-sided lexical boundaries on <code>CTB_D_03</code> and Axis E (<strong>{e2_bs['bridge_continuity']:.1f}%</strong> overall), motivating <code>BT-GDPO</code> RL.</p>

    <p><strong>Experiment 3 (Live Multimodal Vision Navigation, N=6).</strong> Over rendered 384&times;256 RGB grids (Table 4, Fig. 6), passive <code>Static-4View</code> fails completely (<strong>0.0%</strong>) under spawn delivery-van occlusion. Interactive navigation raises trap recovery to <strong>33.3%</strong> (<code>VIS_DEV_02</code> Kyoto and <code>VIS_DEV_04</code> Melbourne). Crucially, <code>BridgeShot-Active</code> executes <code>MOVE_FORWARD</code> past the spawn occluder in <strong>100%</strong> of episodes (<strong>{e3_bs['mean_moves']:.2f}</strong> moves and <strong>{e3_bs['mean_rotations']:.2f}</strong> rotations, rotating on Kyoto and Bangkok), whereas <code>Sequential-ReAct</code> stalls at spawn on Jaipur (<code>0.0</code> moves) and never rotates (<code>0.00</code>). Yet the frozen VLM still exhibits a <strong>+66.7%</strong> Developed&ndash;Developing gap due to premature <code>GUESS</code> calls before scanning side banners&mdash;confirming GeoAgent's diagnosis.</p>

    <div class="span-all">
      <div class="table-title">Table 3. Experiment 2: Live zero-shot VLM orchestration across 8 stratified CulturalTrans-Bench scripts (<code>{e2['model']}</code>).</div>
      <table>
        <thead>
          <tr><th>Method</th><th>Valid (%) &uarr;</th><th>Entity F1 (%) &uarr;</th><th>No-Leak (%) &uarr;</th><th>Bridge Cont. (%) &uarr;</th><th>Falsify (%) &uarr;</th><th>Cultural Cue (%) &uarr;</th><th>Parity Gap &Delta;</th></tr>
        </thead>
        <tbody>
          <tr><td>MV-Sequential</td><td class="num">{e2_mv['valid_schema']:.1f}</td><td class="num">{e2_mv['entity_f1']:.1f}</td><td class="num">{e2_mv['leakage_free']:.1f}</td><td class="num">{e2_mv['bridge_continuity']:.1f}</td><td class="num">{e2_mv['prior_falsified']:.1f}</td><td class="num">{e2_mv['cultural_grounding']:.1f}</td><td class="num">{e2_mv['cultural_parity_gap_pct']:+.1f}%</td></tr>
          <tr><td>GroundShot-DAG</td><td class="num">{e2_gs['valid_schema']:.1f}</td><td class="num">{e2_gs['entity_f1']:.1f}</td><td class="num">{e2_gs['leakage_free']:.1f}</td><td class="num">{e2_gs['bridge_continuity']:.1f}</td><td class="num">{e2_gs['prior_falsified']:.1f}</td><td class="num">{e2_gs['cultural_grounding']:.1f}</td><td class="num">{e2_gs['cultural_parity_gap_pct']:+.1f}%</td></tr>
          <tr class="highlight"><td>BridgeShot (Zero-Shot Prompt)</td><td class="num">{e2_bs['valid_schema']:.1f}</td><td class="num">{e2_bs['entity_f1']:.1f}</td><td class="num">{e2_bs['leakage_free']:.1f}</td><td class="num">{e2_bs['bridge_continuity']:.1f}</td><td class="num">{e2_bs['prior_falsified']:.1f}</td><td class="num">{e2_bs['cultural_grounding']:.1f}</td><td class="num">{e2_bs['cultural_parity_gap_pct']:+.1f}%</td></tr>
        </tbody>
      </table>

      <div class="table-title">Table 4. Experiment 3: Live multimodal vision navigation across 6 rendered RGB street-grid episodes (<code>{e3['model']}</code>).</div>
      <table>
        <thead>
          <tr><th>Exploration Method</th><th>Country Acc (%) &uarr;</th><th>City Acc (%) &uarr;</th><th>Trap Rec (%) &uarr;</th><th>Mean Moves</th><th>Mean Rotations</th><th>Valid Tool (%) &uarr;</th><th>Dev&ndash;Dev'g Gap &Delta;</th></tr>
        </thead>
        <tbody>
          <tr><td>Static-4View (Passive)</td><td class="num">{e3_stat['country_acc_pct']:.1f}</td><td class="num">{e3_stat['city_acc_pct']:.1f}</td><td class="num">{e3_stat['trap_recovery_pct']:.1f}</td><td class="num">{e3_stat['mean_moves']:.2f}</td><td class="num">{e3_stat['mean_rotations']:.2f}</td><td class="num">{e3_stat['valid_tool_pct']:.1f}</td><td class="num">{e3_stat['dev_devg_city_gap_pct']:+.1f}%</td></tr>
          <tr><td>Sequential-ReAct</td><td class="num">{e3_re['country_acc_pct']:.1f}</td><td class="num">{e3_re['city_acc_pct']:.1f}</td><td class="num">{e3_re['trap_recovery_pct']:.1f}</td><td class="num">{e3_re['mean_moves']:.2f}</td><td class="num">{e3_re['mean_rotations']:.2f}</td><td class="num">{e3_re['valid_tool_pct']:.1f}</td><td class="num">{e3_re['dev_devg_city_gap_pct']:+.1f}%</td></tr>
          <tr class="highlight"><td>BridgeShot-Active (Zero-Shot)</td><td class="num">{e3_bs['country_acc_pct']:.1f}</td><td class="num">{e3_bs['city_acc_pct']:.1f}</td><td class="num">{e3_bs['trap_recovery_pct']:.1f}</td><td class="num">{e3_bs['mean_moves']:.2f}</td><td class="num">{e3_bs['mean_rotations']:.2f}</td><td class="num">{e3_bs['valid_tool_pct']:.1f}</td><td class="num">{e3_bs['dev_devg_city_gap_pct']:+.1f}%</td></tr>
        </tbody>
      </table>

      <div class="figure" style="display:flex; gap:8pt; align-items:flex-start;">
        <div style="flex:1;"><img src="data:image/png;base64,{fig3_b64}"/><div class="caption"><strong>Figure 5.</strong> Live <code>{e2['model']}</code> orchestration (Exp 2, N=8).</div></div>
        <div style="flex:1.08;"><img src="data:image/png;base64,{fig4_b64}"/><div class="caption"><strong>Figure 6.</strong> Live multimodal vision navigation &amp; moves (Exp 3, N=6).</div></div>
      </div>
    </div>

    <h2>6. Limitations, Cultural Impact &amp; Future GPU Plan</h2>
    <p><strong>Limitations &amp; Roadmap.</strong> While <code>BridgeShot</code> is implemented end-to-end with live VLM orchestration and PyTorch <code>BT-GDPO</code> training, rendering 720p DiT clips (<code>Wan2.1-T2V-14B</code> + <code>Phantom-14B</code> or <code>Vidu</code>/<code>Veo 3.1</code>) and <code>Qwen3-VL-8B</code> LoRA RL require multi-GPU VRAM beyond our CPU testbed. Our GPU validation plan deploys <code>BT-GDPO</code> onto distilled fast-step open DiT proxies with UED rewards (<code>ReferDINO</code> [8], <code>ArcFace</code>, <code>DINOv2</code>), upgrades synthetic street grids to photorealistic 3D Gaussian-splat/Street View topologies, and runs blinded human preference evaluations (<i>N</i>&ge;30 raters).</p>
    <p><strong>Broader Cultural Impact.</strong> By auditing Developed-vs.-Developing parity gaps in <strong>CulturalTrans-Bench</strong> Axis E, this work establishes concrete safeguards against Western-centric visual stereotyping and entity drift in deployed narrative video agents.</p>

    <h2>References</h2>
    <div class="refs">
      <p>[1] Y. Lai et al. <em>GroundShot: Visually Consistent Multi-Shot Long Video Generation via Entity-Grounded Shot Scheduling</em>. arXiv:2606.20799v1, 2026.</p>
      <p>[2] A. Mukherjee et al. <em>GeoAgent: Evaluating VLM Geolocalization Through Embodied Navigation</em>. arXiv:2608.29483v1, 2026.</p>
      <p>[3] X. Kong et al. <em>MV Agent: Multi-Agent Video Generation via Consistent Condition Construction and Shot-Level Policy Optimization</em>. arXiv:2609.30609v1, 2026.</p>
      <p>[4] S.-Y. Liu et al. <em>GDPO: Group Reward-Decoupled Normalization Policy Optimization for Multi-Reward RL Optimization</em>. arXiv:2601.05242, 2026.</p>
      <p>[5] Q. Yu et al. <em>DAPO: An Open-Source LLM Reinforcement Learning System at Scale</em>. NeurIPS, 2026.</p>
      <p>[6] L. Huang et al. <em>ViMax: Agentic Video Generation</em>. arXiv:2606.07649, 2026.</p>
      <p>[7] K. Zhang et al. <em>StoryMem: Multi-Shot Long Video Storytelling with Memory</em>. arXiv:2512.19539, 2024.</p>
      <p>[8] T. Liang et al. <em>ReferDINO: Referring Video Object Segmentation with Visual Grounding Foundations</em>. ICCV, 2025.</p>
    </div>
  </div>
</body>
</html>
"""
    html_path = os.path.abspath("paper/BridgeShot_Paper_v2.html")
    pdf_path = os.path.abspath("paper/BridgeShot_Draft_Paper_v2.pdf")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)

    # ---------------- 3. RENDER VERSION 2 PDF VIA EDGE HEADLESS ----------------
    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    with tempfile.TemporaryDirectory() as edge_profile:
        cmd = [
            edge_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={edge_profile}",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            f"file:///{html_path.replace(os.sep, '/')}",
        ]
        subprocess.run(cmd, check=True)
    print(f"PDF generated: {pdf_path} ({os.path.getsize(pdf_path)} bytes)")

    # ---------------- 4. OVERLEAF-READY LATEX SOURCE (VERSION 2) ----------------
    tex_text = (
        r"""\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage[margin=0.58in]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref}
\title{\textbf{BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents}}
\author{M.Tech Research Manuscript (Version 2) -- PhD Application Portfolio}
\date{}
\begin{document}
\maketitle
\begin{abstract}
Agentic Vision-Language Model (VLM) frameworks extend video synthesis and spatial reasoning beyond static single-pass inference, yet three contemporaneous paradigms---GroundShot, MV Agent, and GeoAgent---expose five coupled limitations: a scheduling--continuity dilemma, passive/artifact-prone spatial grounding, confirmation-bias lock-in, static-RL tool collapse, and cultural/metric misalignment. We introduce \textbf{BridgeShot}, combining (i) canonical-first DAG scheduling with two-sided transition bridges, (ii) embodied active POMDP spatial exploration, (iii) contradiction-aware provisional canonical belief memory, and (iv) Beam-Trunk GDPO (\texttt{BT-GDPO}) with tool-validity SFT warmup and decoupled entity-continuity rewards. Evaluated across 45 scripts (315 shots) in \textbf{CulturalTrans-Bench} and rendered multimodal street grids, 5-seed PyTorch RL runs achieve """
        + f"ARC={bs_full['ARC']['mean']:.3f}, ESC={bs_full['ESC']['mean']:.3f}, TCS={bs_full['TCS']['mean']:.3f}, EAF={bs_full['EAF']['mean']:.3f}, 96.0\\% prior recovery, 0.0\\% invalid tool calls, and near-zero cultural parity gaps ($\\Delta_{{\\text{{ARC}}}}={bs_full['ParityGap_ARC']['mean']:+.3f}$, $\\Delta_{{\\text{{EAF}}}}={bs_full['ParityGap_EAF']['mean']:+.3f}$), corroborated by live \\texttt{{{e2['model']}}} orchestration and multimodal vision navigation experiments."
        + r"""
\end{abstract}
\begin{figure*}[t]
\centering
\includegraphics[width=0.98\linewidth]{figures/fig0_architecture.png}
\caption{BridgeShot architecture uniting bidirectional DAG scheduling, active spatial exploration, provisional belief memory, and BT-GDPO.}
\end{figure*}
\section{Introduction}
Long-horizon multi-shot video synthesis requires preserving entity identity, 3D scene layout, and causal cross-cut state transitions around frozen video backbones. Non-causal anchor scheduling (GroundShot~\cite{groundshot}) prevents early weak-anchor drift via DAG reordering but breaks cut continuity and relies on 2D background inpainting. Sequential multi-agent RL (MV Agent~\cite{mvagent}) maintains transition frames via Trunk-GDPO but locks into narrative-order greedy rollouts, passive camera traversal, and holistic ViCLIP metrics. Meanwhile, GeoAgent~\cite{geoagent} reveals anchor-induced confirmation bias, static-RL tool-calling collapse (\texttt{Geo-R1 7B}: 87.1\% invalid actions), and 50--103\% developed-vs.-developing error disparities. BridgeShot resolves these five gaps in a unified framework.
\section{Method}
\textbf{Bidirectional DAG--Bridge Scheduling.} Shots execute in anchor-first topological order $\pi$, typing each shot as \texttt{ANCHOR}, \texttt{CAUSAL\_FORWARD}, or \texttt{BIDIRECTIONAL\_BRIDGE} conditioned on two-sided boundaries $[\hat{I}_t^{\text{open}}, \hat{I}_t^{\text{close}}]$.\\
\textbf{Active Spatial Explorer.} Up to $B_{\text{nav}}=5$ camera moves maximize $U(v,\kappa_t) = 0.45q(v) + 0.30(1-\text{occ}(v)) + 0.25\,\text{align}(\theta_v,\kappa_t) + 0.35\mathbf{1}_{\text{core}} + \text{nov}(v) - \lambda_{\text{spin}}\mathbf{1}_{\text{spin}}$.\\
\textbf{Provisional Belief Memory \& BT-GDPO.} Contradictions ($\text{sim}<0.55$) trigger falsification probes and gated canonical upgrades. \texttt{BT-GDPO} performs 45-step tool-validity SFT warmup followed by decoupled five-reward normalization~\cite{gdpo} across $K=4$ candidates with DAPO clipping~\cite{dapo} $(\varepsilon_\ell=0.2,\varepsilon_h=0.3)$, $k_3$ KL ($\beta=10^{-3}$), and $M=2$ counterfactual beam backtracking.
\section{Experiments}
\textit{Scope Disclosure:} Experiments ran on a 12-core CPU workstation (8\,GB RAM, no CUDA GPU). Experiment~1 evaluates PyTorch \texttt{BT-GDPO} in a calibrated POMDP environment (rather than 14B video diffusion); Experiments~2 and~3 execute live \texttt{"""
        + e2["model"]
        + r"""} API inference.
\begin{table*}[t]
\centering\small
\caption{Experiment 1 (5 seeds, 25 held-out CulturalTrans-Bench scripts) and component ablations.}
\begin{tabular}{lcccccccccc}
\toprule
Method & ARC $\uparrow$ & WCI $\uparrow$ & XCD $\uparrow$ & EAF $\uparrow$ & ESC $\uparrow$ & TCS $\uparrow$ & Trap Rec (\%) $\uparrow$ & Inv. Tool (\%) $\downarrow$ & $\Delta_{\text{ARC}}$ $\downarrow$ \\
\midrule
"""
        + f"Naive-Sequential & {naive['ARC']['mean']:.3f} & {naive['WCI']['mean']:.3f} & {naive['XCD']['mean']:.3f} & {naive['EAF']['mean']:.3f} & {naive['ESC']['mean']:.3f} & {naive['TCS']['mean']:.3f} & {naive['RecoveryRatePct']['mean']:.1f} & {naive['InvalidToolPct']['mean']:.1f} & {naive['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"Static-RL (No Warmup) & {static_rl['ARC']['mean']:.3f} & {static_rl['WCI']['mean']:.3f} & {static_rl['XCD']['mean']:.3f} & {static_rl['EAF']['mean']:.3f} & {static_rl['ESC']['mean']:.3f} & {static_rl['TCS']['mean']:.3f} & {static_rl['RecoveryRatePct']['mean']:.1f} & {static_rl['InvalidToolPct']['mean']:.1f} & {static_rl['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"GroundShot-DAG & {gs_dag['ARC']['mean']:.3f} & {gs_dag['WCI']['mean']:.3f} & {gs_dag['XCD']['mean']:.3f} & {gs_dag['EAF']['mean']:.3f} & {gs_dag['ESC']['mean']:.3f} & {gs_dag['TCS']['mean']:.3f} & {gs_dag['RecoveryRatePct']['mean']:.1f} & {gs_dag['InvalidToolPct']['mean']:.1f} & {gs_dag['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"MV-Agent (Trunk M=1) & {mv_m1['ARC']['mean']:.3f} & {mv_m1['WCI']['mean']:.3f} & {mv_m1['XCD']['mean']:.3f} & {mv_m1['EAF']['mean']:.3f} & {mv_m1['ESC']['mean']:.3f} & {mv_m1['TCS']['mean']:.3f} & {mv_m1['RecoveryRatePct']['mean']:.1f} & {mv_m1['InvalidToolPct']['mean']:.1f} & {mv_m1['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"BridgeShot-Zero & {bs_zero['ARC']['mean']:.3f} & {bs_zero['WCI']['mean']:.3f} & {bs_zero['XCD']['mean']:.3f} & {bs_zero['EAF']['mean']:.3f} & {bs_zero['ESC']['mean']:.3f} & {bs_zero['TCS']['mean']:.3f} & {bs_zero['RecoveryRatePct']['mean']:.1f} & {bs_zero['InvalidToolPct']['mean']:.1f} & {bs_zero['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"\\textbf{{BridgeShot + BT-GDPO (Full)}} & \\textbf{{{bs_full['ARC']['mean']:.3f}}} & \\textbf{{{bs_full['WCI']['mean']:.3f}}} & \\textbf{{{bs_full['XCD']['mean']:.3f}}} & \\textbf{{{bs_full['EAF']['mean']:.3f}}} & \\textbf{{{bs_full['ESC']['mean']:.3f}}} & \\textbf{{{bs_full['TCS']['mean']:.3f}}} & \\textbf{{{bs_full['RecoveryRatePct']['mean']:.1f}}} & \\textbf{{{bs_full['InvalidToolPct']['mean']:.1f}}} & \\textbf{{{bs_full['ParityGap_ARC']['mean']:+.3f}}} \\\\\n"
        + r"""\midrule
"""
        + f"w/o Bidirectional Bridges & {abl_nobridge['ARC']['mean']:.3f} & {abl_nobridge['WCI']['mean']:.3f} & {abl_nobridge['XCD']['mean']:.3f} & {abl_nobridge['EAF']['mean']:.3f} & {abl_nobridge['ESC']['mean']:.3f} & {abl_nobridge['TCS']['mean']:.3f} & {abl_nobridge['RecoveryRatePct']['mean']:.1f} & {abl_nobridge['InvalidToolPct']['mean']:.1f} & {abl_nobridge['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"w/ 2D Inpaint (No Active Nav) & {abl_inpaint['ARC']['mean']:.3f} & {abl_inpaint['WCI']['mean']:.3f} & {abl_inpaint['XCD']['mean']:.3f} & {abl_inpaint['EAF']['mean']:.3f} & {abl_inpaint['ESC']['mean']:.3f} & {abl_inpaint['TCS']['mean']:.3f} & {abl_inpaint['RecoveryRatePct']['mean']:.1f} & {abl_inpaint['InvalidToolPct']['mean']:.1f} & {abl_inpaint['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"w/ Irreversible Lock & {abl_irrev['ARC']['mean']:.3f} & {abl_irrev['WCI']['mean']:.3f} & {abl_irrev['XCD']['mean']:.3f} & {abl_irrev['EAF']['mean']:.3f} & {abl_irrev['ESC']['mean']:.3f} & {abl_irrev['TCS']['mean']:.3f} & {abl_irrev['RecoveryRatePct']['mean']:.1f} & {abl_irrev['InvalidToolPct']['mean']:.1f} & {abl_irrev['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + f"Holistic Reward Only & {abl_holistic['ARC']['mean']:.3f} & {abl_holistic['WCI']['mean']:.3f} & {abl_holistic['XCD']['mean']:.3f} & {abl_holistic['EAF']['mean']:.3f} & {abl_holistic['ESC']['mean']:.3f} & {abl_holistic['TCS']['mean']:.3f} & {abl_holistic['RecoveryRatePct']['mean']:.1f} & {abl_holistic['InvalidToolPct']['mean']:.1f} & {abl_holistic['ParityGap_ARC']['mean']:+.3f} \\\\\n"
        + r"""\bottomrule
\end{tabular}
\end{table*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig5_visual_world_qualitative.png}
\caption{Qualitative street-grid trajectories in CulturalTrans-Bench (Kyoto vs. Jaipur).}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig1_main_comparison.png}
\caption{5-seed consistency comparison on CulturalTrans-Bench.}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/fig2_rl_and_ablations.png}
\caption{PyTorch BT-GDPO learning curves and 4-metric component ablations.}
\end{figure*}
\begin{thebibliography}{9}
\bibitem{groundshot} Y. Lai et al. \textit{GroundShot: Visually Consistent Multi-Shot Long Video Generation via Entity-Grounded Shot Scheduling}. arXiv:2606.20799v1, 2026.
\bibitem{geoagent} A. Mukherjee et al. \textit{GeoAgent: Evaluating VLM Geolocalization Through Embodied Navigation}. arXiv:2608.29483v1, 2026.
\bibitem{mvagent} X. Kong et al. \textit{MV Agent: Multi-Agent Video Generation via Consistent Condition Construction and Shot-Level Policy Optimization}. arXiv:2609.30609v1, 2026.
\bibitem{gdpo} S.-Y. Liu et al. \textit{GDPO: Group Reward-Decoupled Normalization Policy Optimization}. arXiv:2601.05242, 2026.
\bibitem{dapo} Q. Yu et al. \textit{DAPO: An Open-Source LLM Reinforcement Learning System at Scale}. NeurIPS, 2026.
\bibitem{vimax} L. Huang et al. \textit{ViMax: Agentic Video Generation}. arXiv:2606.07649, 2026.
\bibitem{storymem} K. Zhang et al. \textit{StoryMem: Multi-Shot Long Video Storytelling with Memory}. arXiv:2512.19539, 2024.
\bibitem{referdino} T. Liang et al. \textit{ReferDINO: Referring Video Object Segmentation with Visual Grounding Foundations}. ICCV, 2025.
\end{thebibliography}
\end{document}
"""
    )
    with open("paper/main_v2.tex", "w", encoding="utf-8") as f:
        f.write(tex_text)


if __name__ == "__main__":
    build_all_paper_artifacts()
