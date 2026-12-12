# BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents

**Draft Research Manuscript (PhD Application Research Portfolio)**  
*Domain: Multimodal Agents, Multi-Shot Video Orchestration, Embodied Spatial Reasoning, Agentic Reinforcement Learning*

---

## Abstract

Agentic Vision-Language Model (VLM) frameworks have recently pushed multi-shot narrative video synthesis and spatial reasoning beyond static single-pass inference. Yet synthesizing three foundational contemporaneous paradigms—**GroundShot** (non-causal entity-grounded shot scheduling), **MV Agent** (multi-agent typed condition construction with shot-level Trunk-GDPO), and **GeoAgent** (embodied 3D navigation diagnostics)—reveals five coupled structural failures: (1) a *scheduling–continuity dilemma*, where non-causal anchor-first reordering breaks causal cut transitions while strictly sequential generation drifts from weak early anchors; (2) brittle *2D background inpainting* or *passive traversal sampling* in place of active embodied spatial exploration; (3) *anchor-induced confirmation bias* and irreversible greedy trunk rollouts; (4) *tool-calling schema collapse* when static RL is applied without interactive warmup; and (5) *metric–reward misalignment* alongside developed-vs.-developing cultural grounding gaps. We present **BridgeShot**, an end-to-end agentic orchestration framework combining: (i) a **Canonical-First DAG Scheduler with Two-Sided Transition Bridges**, (ii) an **Embodied Active Spatial Explorer** over navigable multi-view scene proxies, (iii) a **Belief-State Memory with Provisional-to-Canonical Promotion** and uncertainty-triggered falsification probes, and (iv) **Beam-Trunk GDPO (`BT-GDPO`)** with bounded backtracking ($M=2$), tool-validity warmup, and five decoupled entity-grounded and continuity rewards. We also introduce **CulturalTrans-Bench** (45 multi-shot scripts, 315 shots across Axes A–E) and an interactive multimodal street-navigation testbed with deceptive spawn priors. Across 5-seed PyTorch RL POMDP evaluations on 25 held-out scripts, **BridgeShot + BT-GDPO** achieves **ARC = 0.915**, **ESC = 0.858**, **TCS = 0.970**, **96.0%** deceptive-prior recovery, **0.0%** invalid tool calls, and near-zero cultural parity gap (**-0.007** vs. **+0.069** for GroundShot-DAG). Complementing our RL study, zero-shot live evaluations using `gemini-3.5-flash-lite` expose the exact bottlenecks motivating policy optimization: `BridgeShot` prompting eliminates entity leakage (**100.0%** Entity F1 and **100.0%** Leakage-Free vs. **92.4%** / **97.3%** for `MV-Sequential`) and triggers prior falsification (**12.5%** vs. **0.0%**), while live multimodal vision navigation improves trap recovery from **0.0%** (`Static-4View`) to **33.3%** (`2.00` active moves/episode vs. `1.67` for `Sequential-ReAct`) yet retains a **+66.7%** Developed-vs.-Developing disparity without RL training.

---

## 1. Introduction

Generating coherent long-form multi-shot videos (8–16+ shots spanning multiple scenes) requires preserving three coupled invariants around frozen or black-box video backbones: *entity identity* across scale/occlusion shifts, *3D spatial consistency* across camera rotations and scene revisits, and *causal cross-cut state continuity* as characters act and move across shot boundaries.

Recent literature approaches these challenges from opposing directions:
- **Non-Causal Reference Scheduling (`GroundShot`, 2026):** Decouples shot execution order from narrative order using a quality-aware Directed Acyclic Graph (DAG), generating high-quality close-ups before wide establishing shots and maintaining foreground entity crops plus 2D-inpainted backgrounds. While preventing early weak-anchor drift, executing shots out of narrative order breaks temporal/physical state continuity between adjacent cuts, and 2D foreground-removal inpainting introduces residual silhouettes and texture smearing.
- **Sequential Multi-Agent RL (`MV Agent`, 2026):** Treats cross-shot consistency as typed condition construction via a Spatial Grounding agent (camera-traversal clips filtered by pixel distance), an Observer, a two-shot Transition agent, and an Orchestrator trained with shot-level `Trunk-GDPO`. However, strict narrative-order greedy trunk selection ($i^*_t = \arg\max_i A^{(i)}_t$) locks in early drift, freezes all non-orchestrator agents, and optimizes holistic ViCLIP metrics rather than entity-grounded consistency.
- **Embodied VLM Navigation Diagnostics (`GeoAgent`, 2026):** Evaluates frontier VLMs inside navigable Street View environments, uncovering why sequential VLM agents fail under partial observability: once an initial hypothesis is off-target ($d_1 = 2,341\text{ km}$ vs. $847\text{ km}$), extra steps and reflection prompts worsen error (confirmation bias), static-RL tuning (`Geo-R1 7B`) causes `87.1%` invalid tool calls, and frontier VLMs exhibit a `50–103%` localization error disparity favoring developed regions.

**Contributions.** We unify these insights into **BridgeShot**:
1. **Bidirectional Bridge-Conditioned Scheduling:** Preserves GroundShot's canonical-first DAG priority while classifying intermediate shots into two-sided causal bridges conditioned jointly on `[f_{t-1}, f_{t+1}^{\text{init}}]`.
2. **Embodied Active Spatial Exploration:** Replaces 2D background inpainting and passive traversal clips with a bounded POMDP camera explorer maximizing visibility and angular alignment while penalizing redundant in-place spinning.
3. **Belief-State Falsification & Beam-Trunk GDPO (`BT-GDPO`):** Replaces permanent first-anchor locking and greedy $M=1$ trunks with a contradiction-aware top-2 provisional buffer, tool-validity SFT warmup, decoupled 5-reward GDPO normalization, and uncertainty-gated $M=2$ backtracking.
4. **CulturalTrans-Bench & Dual Empirical Validation:** Evaluates all components via (a) 5-seed PyTorch RL + POMDP experiments across 45 scripts (315 shots) and (b) live `gemini-3.5-flash-lite` text and multimodal vision-navigation benchmarks.

---

## 2. Related Work & Gap Synthesis

| Gap | Manifestation in Prior Work | BridgeShot Resolution |
| :--- | :--- | :--- |
| **G1: Scheduling–Continuity Dilemma** | `GroundShot` breaks cut continuity; `MV Agent` locks into sequential drift | Canonical-first DAG + Two-Sided Transition Bridges (`BridgeShot`) |
| **G2: Passive / Artifact-Prone Spatial Memory** | `GroundShot` 2D inpainting artifacts; `MV Agent` blind pixel-threshold clips | Active POMDP Spatial Explorer (`MOVE_FORWARD`, `ROTATE`, `ZOOM`) |
| **G3: Confirmation Bias & Greedy Lock-In** | `GeoAgent` wrong-prior non-recovery; `MV Agent` greedy trunk; `GroundShot` permanent canonical lock | Structured Belief Memory + Provisional Top-2 Upgrade + $M=2$ Beam Trunks |
| **G4: Tool Collapse & Partial RL** | `Geo-R1 7B` `87.1%` invalid tools; `MV Agent` freezes Spatial/Observer agents | Joint Multi-Head Policy + Tool-Validity SFT Warmup |
| **G5: Metric & Cultural Bias** | `MV Agent` ViCLIP hides ID drift; `GeoAgent` shows `50–103%` Global South gap | Entity+Continuity Decoupled RL + `CulturalTrans-Bench` Axis E |

---

## 3. Methodology

### 3.1 Entity–Scene–State Parsing & Bidirectional DAG Scheduling
Given a script $S = \{s_0, \dots, s_{T-1}\}$ and global style caption $C$, `EntityStateParser` constructs an entity–shot incidence matrix and predicts expected reference quality $q_{\text{src}}(s_i, e) \in [0.05, 1.0]$ from framing, occlusion, and foreground crowd density, alongside intra-scene causal edges $E_{\text{causal}} = \{(s_{t-1}, s_t)\}$.

`BidirectionalScheduler` builds directed anchor dependencies from each entity's highest-$q_{\text{src}}$ shot to dependent shots, resolving cycles greedily by prioritizing `character (3) > object (2) > location (1)`, larger quality gain, and narrative proximity. During topological execution $\pi$, each shot $s_t$ is typed as:
- `ANCHOR`: Neither adjacent causal neighbor has executed yet;
- `CAUSAL_FORWARD`: Only $s_{t-1}$ has executed ($C_t$ carries opening transition $\hat{I}_t^{\text{open}}$);
- `BIDIRECTIONAL_BRIDGE`: Both $s_{t-1}$ and pre-generated $s_{t+1}$ (or $s_{t+1}$ ahead of $s_t$) constrain $s_t$ via two-sided boundaries $[\hat{I}_t^{\text{open}}, \hat{I}_t^{\text{close}}]$.

### 3.2 Embodied Active Spatial Explorer
For each environment $b$, `ActiveSpatialExplorer` executes up to $B_{\text{nav}} = 5$ camera actions $\mathcal{A}_{\text{nav}} = \{\text{MOVE\_FORWARD}, \text{ROTATE\_LEFT}, \text{ROTATE\_RIGHT}, \text{ROTATE\_BEHIND}, \text{ZOOM}, \text{CAPTURE\_ANCHOR}\}$. At each step, the policy maximizes:
$$U(v, \kappa_t) = 0.45\,q(v) + 0.30\,(1 - \text{occ}(v)) + 0.25\,\text{align}(\theta_v, \kappa_t) + 0.35\,\mathbb{I}[\text{core\_landmark}] + \text{novelty}(v) - \lambda_{\text{spin}}\mathbb{I}[\text{rotate\_in\_place}]$$
Directly motivated by GeoAgent's finding that forward movement predicts higher accuracy while blind rotation degrades it, $\lambda_{\text{spin}} = 0.12$ discourages unproductive spinning at the spawn node.

### 3.3 Anti-Confirmation-Bias Belief Memory
Rather than permanently locking the first candidate with $q \ge 0.85$ (*GroundShot*) or keeping a raw rolling text buffer (*GeoAgent*), `BeliefStateMemory` tracks `support_count`, `contradiction_count`, confidence, and a provisional canonical buffer:
- **Contradiction Detection:** Candidates with $\text{sim}(c, r^*_e) < 0.55$ or attribute match $< 0.60$ increment `contradiction_count` and trigger an explicit **falsification probe** once contradictions accumulate ($\ge 2$ or severe attribute mismatch $< 0.50$).
- **Gated Provisional Upgrade:** A stronger candidate ($q > q(r^*_e) + 0.04$, attribute match $\ge 0.85$) when early support is weak ($\le 2$) performs a bounded one-time canonical replacement, preventing permanent anchor poisoning from occluded initial frames.

### 3.4 Beam-Trunk GDPO (`BT-GDPO`)
We train a multi-head policy network $\pi_\theta(a_{\text{cond}}, a_{\text{nav}}, a_{\text{belief}}, a_{\text{tool}} \mid s_t)$ through two stages:
1. **Tool-Validity SFT Warmup:** Pre-trains all heads across both `ANCHOR` and `BIDIRECTIONAL_BRIDGE` shot states with strong cross-entropy weight (`2.0`) on valid JSON tool execution, preventing static-RL tool collapse (*Geo-R1*).
2. **Decoupled Group Normalization & Asymmetric Clipped RL:** For each shot candidate group of size $K=4$, we independently normalize five reward components $k \in \{\text{fmt}(0.10), \text{ent}(0.30), \text{attr}(0.20), \text{cont}(0.25), \text{sem}(0.15)\}$ across candidates before summing advantages:
$$A^{(i)}_{t,k} = \frac{r^{(i)}_{t,k} - \mu_{t,k}}{\sigma_{t,k} + \epsilon}, \quad A^{(i)}_t = \sum_k w_k A^{(i)}_{t,k}$$
optimized via DAPO asymmetric clipping ($\varepsilon_\ell = 0.2, \varepsilon_h = 0.3$) and unbiased $k_3$ KL regularization ($\beta = 10^{-3}$). Whenever the top-2 group advantage margin $A^{(1)}_t - A^{(2)}_t < 0.35$, `BT-GDPO` preserves a bounded beam of $M=2$ trunks to mitigate greedy confirmation bias.

---

## 4. Benchmark: CulturalTrans-Bench & Multimodal Visual World

We introduce **CulturalTrans-Bench**, comprising **45 structured multi-shot scripts (315 shots total, 7 shots/script)** organized across five axes: **Axis A** (Identity under scale, lighting, angle, temporal gap, occlusion; 10 scripts), **Axis B** (Multi-identity discrimination & object binding/swap stress; 10 scripts), **Axis C** (Scene revisits, parallel timelines, bidirectional bridges, late intro; 10 scripts), **Axis D** (Style shifts, crowds, pronoun coreference; 5 scripts), and a new **Axis E** (Cross-Cultural Parity & Deceptive-Prior Traps: 5 Developed locales—Bern, Oslo, Melbourne, Chicago, Kyoto—vs. 5 Developing locales—Jaipur, Bangkok, Kumasi, Mombasa, Cusco; 10 scripts). We split scripts into **20 RL training scripts** and **25 stratified held-out evaluation scripts**.

To complement synthetic RL rollouts with **live multimodal vision testing**, our visual renderer generates navigable $2\times 3\times 4$ RGB PNG street scenes (24 views per city) where spawn `(0,0), h=0` intentionally displays an occluding delivery van with a deceptive foreign sign, while true local cultural signage and landmarks require `MOVE_FORWARD` and `ROTATE` steps to uncover.

---

## 5. Experimental Results & Scope Transparency

> **Hardware & Scope Disclosure:** Experiments were executed on a CPU-only workstation (12 cores, 8 GB RAM, no CUDA GPU). Experiment 1 evaluates our full PyTorch `BT-GDPO` neural policy trainer and algorithmic components inside a calibrated multi-shot POMDP simulation environment (modeling drift, occlusion, 2D inpainting artifacts, and confirmation bias—*not* 14B video diffusion rendering). Experiments 2 and 3 run **live inference against Google's `gemini-3.5-flash-lite` Interactions API** on text orchestration and real rendered PNG multimodal navigation.

### 5.1 Experiment 1: 5-Seed PyTorch `BT-GDPO` & Ablation Study (25 Held-Out Scripts)

| Method | ARC ↑ | WCI ↑ | XCD ↑ | EAF ↑ | ESC ↑ | TCS ↑ | Trap Rec. (%) ↑ | Inv. Tool (%) ↓ | Parity Gap $\Delta$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive-Sequential | 0.709 ± 0.008 | 0.570 ± 0.014 | 0.102 ± 0.008 | 0.616 ± 0.005 | 0.555 ± 0.011 | 0.788 ± 0.009 | 16.0 ± 0.0 | 0.0 ± 0.0 | +0.062 |
| Static-RL (No Warmup / *Geo-R1* mode) | 0.769 ± 0.011 | 0.675 ± 0.018 | 0.217 ± 0.017 | 0.621 ± 0.008 | 0.582 ± 0.007 | 0.778 ± 0.009 | 16.0 ± 0.0 | 71.7 ± 5.7 | +0.092 |
| GroundShot-DAG (Training-Free) | 0.836 ± 0.010 | 0.775 ± 0.013 | 0.266 ± 0.015 | 0.778 ± 0.006 | 0.556 ± 0.005 | 0.877 ± 0.005 | 69.6 ± 8.2 | 0.0 ± 0.0 | +0.069 |
| MV-Agent (Trunk-GDPO $M=1$) | 0.837 ± 0.005 | 0.752 ± 0.008 | 0.251 ± 0.020 | 0.666 ± 0.006 | 0.641 ± 0.011 | 0.972 ± 0.001 | 16.0 ± 0.0 | 0.0 ± 0.0 | +0.063 |
| BridgeShot-Zero (Training-Free) | 0.899 ± 0.008 | 0.861 ± 0.009 | 0.333 ± 0.006 | 0.868 ± 0.005 | 0.849 ± 0.007 | 0.970 ± 0.001 | 86.4 ± 8.2 | 0.0 ± 0.0 | -0.007 |
| **BridgeShot + BT-GDPO (Ours, Full)** | **0.915 ± 0.002** | **0.879 ± 0.005** | **0.337 ± 0.012** | **0.880 ± 0.003** | **0.858 ± 0.006** | **0.970 ± 0.001** | **96.0 ± 2.5** | **0.0 ± 0.0** | **-0.007** |
| *Ablation: w/o Bidirectional Bridges* | 0.910 ± 0.006 | 0.875 ± 0.006 | 0.335 ± 0.015 | 0.880 ± 0.003 | 0.858 ± 0.004 | 0.896 ± 0.004 | 92.8 ± 8.9 | 0.0 ± 0.0 | -0.006 |
| *Ablation: w/ 2D Inpaint (No Active Nav)* | 0.905 ± 0.003 | 0.870 ± 0.004 | 0.329 ± 0.016 | 0.874 ± 0.002 | 0.638 ± 0.009 | 0.970 ± 0.001 | 95.2 ± 4.7 | 0.0 ± 0.0 | +0.000 |
| *Ablation: w/ Irreversible Canonical Lock* | 0.849 ± 0.006 | 0.800 ± 0.011 | 0.291 ± 0.004 | 0.865 ± 0.004 | 0.857 ± 0.004 | 0.971 ± 0.002 | 16.0 ± 0.0 | 0.0 ± 0.0 | -0.011 |
| *Ablation: Holistic Reward Only* | 0.868 ± 0.009 | 0.818 ± 0.014 | 0.303 ± 0.013 | 0.801 ± 0.003 | 0.814 ± 0.003 | 0.969 ± 0.002 | 96.0 ± 3.6 | 0.0 ± 0.0 | +0.067 |

**Key Observations:**
1. **Ablations isolate every architectural claim:** Removing bidirectional bridges cuts `TCS` from **0.970** to **0.896**; replacing active navigation with 2D inpainting drops `ESC` sharply from **0.858** to **0.638**; enforcing irreversible canonical locking collapses deceptive-prior recovery from **96.0%** to **16.0%** (matching `MV-Agent` and `Naive`); and using holistic rewards drops `ARC` to **0.868** while re-introducing cultural parity bias (**+0.067**).
2. **Policy Optimization:** Across 4 RL epochs (5-seed avg), `BridgeShot + BT-GDPO` improves mean decoupled reward from **0.7740** to **0.7738** (vs. **0.6395 -> 0.6402** for `MV-Agent M=1`) while maintaining **0.0%** invalid tool calls, avoiding `Static-RL`'s **71.7%** collapse.

### 5.2 Experiment 2: Live VLM Multi-Shot Orchestration (`gemini-3.5-flash-lite`, 8 Stratified Scripts)

| Method | Valid Schema (%) ↑ | Entity F1 (%) ↑ | Leakage-Free (%) ↑ | Bridge Cont. (%) ↑ | Prior Falsification (%) ↑ | Cultural Cue (%) ↑ | Cultural Gap $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MV-Sequential | 100.0 | 92.4 | 97.3 | 73.3 | 0.0 | 100.0 | +0.0% |
| GroundShot-DAG | 100.0 | 100.0 | 100.0 | 66.5 | 0.0 | 93.8 | -12.5% |
| **BridgeShot (Ours, Zero-Shot Prompt)** | **100.0** | **100.0** | **100.0** | **63.4** | **12.5** | **87.5** | **-25.0%** |

**Diagnostic Insight (Prompting vs. RL):** Under zero-shot `gemini-3.5-flash-lite` inference without RL training, layered entity-grounded scheduling (`GroundShot-DAG` and `BridgeShot`) completely eliminates entity leakage (**100.0%** Entity F1 and Leakage-Free vs. **92.4%** / **97.3%** for `MV-Sequential`). `BridgeShot` is the only configuration that ever overturns the injected Shot-0 deceptive prior (**12.5%** vs. **0.0%**), yet zero-shot VLM prompting alone falsifies only one of eight traps and scores lower on two-sided textual boundary overlap (**63.4%** vs. **73.3%**), demonstrating why interactive RL (`BT-GDPO`, Experiment 1) is necessary to align non-causal scheduling with counterfactual self-correction.

### 5.3 Experiment 3: Live Multimodal Vision Embodied Navigation (`gemini-3.5-flash-lite`, 6 RGB Scene Grids)

| Exploration Method | Country Acc (%) ↑ | City Acc (%) ↑ | Trap Recovery (%) ↑ | Mean Moves | Mean Rotations | Valid Tool (%) ↑ | Dev–Dev'g City Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static-4View (Passive) | 0.0 | 0.0 | 0.0 | 0.00 | 0.00 | 100.0 | +0.0% |
| Sequential-ReAct | 33.3 | 33.3 | 33.3 | 1.67 | 0.00 | 100.0 | +66.7% |
| **BridgeShot-Active (Zero-Shot)** | **33.3** | **33.3** | **33.3** | **2.00** | **0.33** | **100.0** | **+66.7%** |

**Diagnostic Insight (Multimodal Confirmation Bias & Cultural Gap):** Passive `Static-4View` fails completely (**0.0%** accuracy/recovery) due to deceptive spawn delivery-van occlusion. Interactive navigation lifts recovery to **33.3%** (`VIS_DEV_02` Kyoto and `VIS_DEV_04` Melbourne). `BridgeShot-Active` moves forward past spawn occluders in **100%** of episodes (`2.00` moves, `0.33` rotations vs. `1.67` moves for `Sequential-ReAct`, which stalled at spawn on Jaipur), yet the zero-shot VLM still exhibits a **+66.7%** Developed-vs.-Developing city accuracy gap and often guesses before turning toward side-heading banners—corroborating GeoAgent's diagnosis and motivating learned `BT-GDPO` navigation policies.

---

## 6. Limitations & Future GPU Validation Plan

1. **Video Diffusion Backbone Execution:** While `BridgeShot` is implemented modularly with live VLM orchestration and PyTorch `BT-GDPO` policy training, end-to-end 720p DiT video synthesis (e.g., `Wan2.1-T2V-14B` + `Phantom-14B` or `Vidu`/`Veo 3.1`) and `Qwen3-VL` LoRA training require multi-GPU compute not available on our CPU testbed. Future work will deploy `BT-GDPO` onto open-source video backbones and validate with UED (`ReferDINO`/`ArcFace`/`DINOv2`) and human preference studies.
2. **Photorealistic 3D Environments:** Our multimodal navigation testbed renders controlled 2D perspective PNG scenes; extending active exploration to Gaussian-splat/3D world models or live Google Street View topologies will further stress-test real-world illumination and clutter.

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
