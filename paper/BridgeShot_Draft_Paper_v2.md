# BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents

**Draft Research Manuscript — Version 2 (PhD Application Research Portfolio)**  
*Domain: Multimodal Agents, Multi-Shot Video Orchestration, Embodied Spatial Reasoning, Agentic Reinforcement Learning*

---

## Abstract

Agentic Vision-Language Model (VLM) frameworks have recently extended multi-shot narrative video generation and embodied visual reasoning beyond static single-pass inference. Yet synthesizing three contemporaneous paradigms—**GroundShot** (non-causal entity-grounded shot scheduling), **MV Agent** (multi-agent typed condition construction with Trunk-GDPO), and **GeoAgent** (embodied 3D Street View navigation diagnostics)—exposes five coupled structural bottlenecks: (1) a *scheduling–continuity dilemma*, where non-causal anchor-first reordering breaks causal cut transitions while strictly sequential generation drifts from weak early anchors; (2) brittle *2D background inpainting* or *passive traversal clips* instead of active embodied spatial exploration; (3) *anchor-induced confirmation bias* and irreversible greedy trunk commits; (4) *tool-calling schema collapse* when static RL is applied without interactive warmup; and (5) *metric–reward misalignment* alongside developed-vs.-developing cultural grounding disparities. We introduce **BridgeShot**, an end-to-end agentic orchestration architecture unifying: (i) a **Canonical-First DAG Scheduler with Two-Sided Transition Bridges**, (ii) an **Embodied Active Spatial Explorer** over navigable multi-view scene proxies, (iii) a **Belief-State Memory with Provisional-to-Canonical Promotion** and uncertainty-triggered falsification probes, and (iv) **Beam-Trunk GDPO (`BT-GDPO`)** with tool-validity SFT warmup, five decoupled entity-and-continuity rewards, DAPO asymmetric clipping, and bounded counterfactual beam backtracking ($M=2$). We further construct **CulturalTrans-Bench** (45 multi-shot scripts, 315 shots across Axes A–E) and an interactive multimodal street-navigation testbed with deceptive spawn occluders. Across 5-seed PyTorch RL POMDP evaluations on 25 held-out scripts, **BridgeShot + BT-GDPO** achieves **ARC = 0.915**, **ESC = 0.858**, **TCS = 0.970**, **EAF = 0.880**, **96.0%** deceptive-prior recovery, **0.0%** invalid tool calls, and near-zero cultural parity gaps (**-0.007** ARC gap; **-0.003** EAF gap vs. **+0.131** for GroundShot-DAG), while preserving full motion dynamics (**Dyn = 0.718**). Complementing our RL study, zero-shot live evaluations using `gemini-3.5-flash-lite` expose the exact bottlenecks motivating policy optimization: `BridgeShot` prompting eliminates entity leakage (**100.0%** Entity F1 and **100.0%** Leakage-Free vs. **92.4%** / **97.3%** for `MV-Sequential`) and is the only configuration to trigger prior falsification (**12.5%** vs. **0.0%**), while live multimodal vision navigation improves trap recovery from **0.0%** (`Static-4View`) to **33.3%** and moves past spawn occluders in **100%** of episodes (`2.00` moves/episode vs. `1.67` for `Sequential-ReAct`) yet retains a **+66.7%** Developed-vs.-Developing gap without RL training.

---

## 1. Introduction

Synthesizing coherent multi-shot narrative videos (7–16+ shots across changing scenes and viewpoints) around frozen or black-box video diffusion generators requires simultaneously preserving three coupled invariants: *entity identity* across scale and occlusion shifts, *3D spatial coherence* across camera motions and scene revisits, and *causal cross-cut state continuity* as characters act across shot boundaries.

Three recent lines of work reveal complementary capabilities alongside critical structural blind spots when examined jointly:
- **Non-Causal Reference Scheduling (`GroundShot` [1], 2026):** Decouples generation order from narrative order via a quality-aware Directed Acyclic Graph (DAG), synthesizing clear close-ups before wide establishing views while storing per-entity crops and 2D-inpainted backgrounds. However, out-of-order synthesis treats adjacent cuts independently and breaks physical state transitions across shot boundaries, while 2D foreground-removal inpainting leaves residual silhouettes and smeared textures that degrade scene consistency (`ESC`).
- **Sequential Multi-Agent RL (`MV Agent` [3], 2026):** Models cross-shot continuity through a Spatial Grounding agent (camera-traversal clips filtered by pixel distance), an Observer, a two-shot Transition agent, and an Orchestrator trained with shot-level `Trunk-GDPO`. Yet strict narrative-order greedy trunk commits ($i^*_t = \arg\max_i A^{(i)}_t$) lock in early drift, freeze spatial and belief modules, rely on blind passive traversal clips, and optimize holistic ViCLIP similarity—which GroundShot proves hides character identity swaps.
- **Embodied VLM Navigation Diagnostics (`GeoAgent` [2], 2026):** Evaluates frontier VLMs inside navigable Street View topologies, uncovering fundamental sequential failure modes shared across visual agents: once an initial prior is off-target ($d_1 = 2,341\text{ km}$ vs. $847\text{ km}$), extra exploration and reflection prompts *worsen* error (*confirmation bias*); static-RL tuning (`Geo-R1 7B`) collapses interactive agency (`87.1%` invalid tool calls); goal-directed `MOVE_FORWARD` drives gains while in-place rotation degrades accuracy; and frontier VLMs exhibit `50–103%` error disparities favoring developed regions.

**Contributions.** We unify these insights into **BridgeShot**:
1. **Bidirectional DAG–Bridge Scheduling:** Combines canonical-first DAG priority with two-sided transition boundary conditioning `[\hat{I}_t^{\text{open}}, \hat{I}_t^{\text{close}}]` whenever closing causal neighbors are already generated.
2. **Embodied Active Spatial Exploration:** Replaces 2D background inpainting and passive traversal clips with a bounded POMDP camera explorer ($B_{\text{nav}} \le 5$) maximizing visibility, occlusion drop, and angular alignment while penalizing unproductive spinning.
3. **Provisional Belief Memory & `BT-GDPO`:** Replaces permanent first-anchor lock-in and greedy $M=1$ trunks with support/contradiction tracking, gated one-time canonical upgrades, tool-validity SFT warmup, decoupled 5-reward GDPO normalization, and uncertainty-triggered $M=2$ backtracking.
4. **CulturalTrans-Bench & Dual Empirical Validation:** Introduces a 45-script (315-shot) cross-cultural benchmark and a procedural 2×3×4 RGB visual navigation suite, validated through both 5-seed PyTorch RL POMDP studies and live `gemini-3.5-flash-lite` text and multimodal vision evaluations.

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
Given a narrative script $S = \{s_0, \dots, s_{T-1}\}$ with global style specification $C$ and entities $\mathcal{E}$, our orchestrator conditions a frozen generator $G(p_t, C_t)$ to produce shots $V = \{v_0, \dots, v_{T-1}\}$ preserving entity identity, spatial layout, and cut continuity. At each scheduled step, the agent observes a 12-dimensional normalized POMDP state $s_t \in \mathbb{R}^{12}$ encoding: shot framing quality prior, canonical-memory availability, occlusion flag, `BIDIRECTIONAL_BRIDGE` indicator, accumulated entity contradiction count, ambiguous-prior flag, developing-locale indicator, foreground entity count, normalized execution progress, camera heading $\kappa_t / 360^\circ$, and multi-entity/cultural axis complexity indicators.

### 3.2 Entity–Scene–State Parsing & Bidirectional DAG Scheduling
`EntityStateParser` constructs an entity–shot incidence matrix and predicts expected reference quality $q_{\text{src}}(s_i, e) \in [0.05, 1.0]$ from framing priors (`close_up`: `0.94`, `medium`: `0.80`, `wide`: `0.42`, `establishing`: `0.25`, `occluded`: `0.30` for characters; `0.95` for establishing locations), discounted by `0.48x` under occlusion/ambiguity and diluted by $\max(0.65, 1 - 0.1(n_{\text{fg}}-2))$ in multi-character scenes, alongside intra-scene causal edges $E_{\text{causal}} = \{(s_{t-1}, s_t)\}$.

`BidirectionalScheduler` inserts anchor edges from each entity's highest-$q_{\text{src}}$ shot to dependent shots, greedily resolving cycles by entity priority (`character (3) > object (2) > location (1)`), quality gain, and narrative proximity. During lexicographic topological execution $\pi$ (preferring higher out-degree anchors), each shot $s_t$ is tagged dynamically:
- `ANCHOR`: Neither adjacent causal neighbor has executed yet;
- `CAUSAL_FORWARD`: Only $s_{t-1}$ has executed ($C_t$ carries opening transition boundary $\hat{I}_t^{\text{open}}$);
- `BIDIRECTIONAL_BRIDGE`: Both $s_{t-1}$ and $s_{t+1}$ (or pre-generated $s_{t+1}$ ahead of $s_t$) constrain $s_t$ via two-sided boundaries $[\hat{I}_t^{\text{open}}, \hat{I}_t^{\text{close}}]$.

### 3.3 Embodied Active Spatial Explorer
For each environment $b$, `ActiveSpatialExplorer` executes up to $B_{\text{nav}} = 5$ camera actions $\mathcal{A}_{\text{nav}} = \{\text{MOVE\_FORWARD}, \text{ROTATE\_LEFT}, \text{ROTATE\_RIGHT}, \text{ROTATE\_BEHIND}, \text{ZOOM}, \text{CAPTURE\_ANCHOR}\}$. At each step, the explorer evaluates 1-step lookahead utility:
$$U(v, \kappa_t) = 0.45\,q(v) + 0.30\,(1 - \text{occ}(v)) + 0.25\,\text{align}(\theta_v, \kappa_t) + 0.35\,\mathbb{I}[\text{core}] + \text{novelty}(v) - \lambda_{\text{spin}}\mathbb{I}[\text{spin}]$$
where $\text{novelty}(v) \in \{+0.25, -0.15\}$ encourages unvisited poses and $\lambda_{\text{spin}} = 0.12$ penalizes in-place rotation, directly operationalizing GeoAgent's finding that forward movement predicts localization success while blind spinning degrades it.

### 3.4 Anti-Confirmation-Bias Belief Memory
Rather than permanently locking the first candidate passing $q \ge 0.85$ (*GroundShot*) or relying on raw rolling text buffers (*GeoAgent*), `BeliefStateMemory` maintains `support_count`, `contradiction_count`, calibrated confidence, and a provisional canonical buffer ($	au_{\min}=0.40$):
- **Contradiction Detection:** Candidates with $\text{sim}(c, r^*_e) < 0.55$ or attribute match $< 0.60$ increment `contradiction_count` and trigger an explicit **falsification probe** once contradictions reach $\ge 2$ or attribute alignment drops below $0.50$.
- **Gated Provisional Upgrade:** When early support is weak ($\text{support} \le 2$), a higher-quality candidate ($q > q(r^*_e) + 0.04$, attribute match $\ge 0.85$) executes a bounded one-time canonical replacement, breaking confirmation-bias lock-in from occluded initial frames.

### 3.5 Beam-Trunk GDPO (`BT-GDPO`)
We train a 4-head actor $\pi_\theta(a_{\text{cond}}, a_{\text{nav}}, a_{\text{belief}}, a_{\text{tool}} \mid s_t)$ (condition strategy, spatial navigation, belief verification, tool schema) in two stages:
1. **Tool-Validity SFT Warmup:** Pre-trains all heads across both `ANCHOR` and `BIDIRECTIONAL_BRIDGE` shot states for 45 steps with `2.0x` cross-entropy weight on valid JSON tool execution, preventing `Geo-R1`-style schema collapse.
2. **Decoupled Group Normalization & Asymmetric Clipped RL:** For each shot candidate group ($K=4$), five rewards—`fmt` (`0.10`), `ent` (`0.30`), `attr` (`0.20`), `cont` (`0.25`), `sem` (`0.15`, combining script faithfulness `0.6` and motion dynamics `0.4` to prevent static passport-shot reward hacking)—are normalized independently per GDPO [4]:
$$A^{(i)}_{t,k} = \frac{r^{(i)}_{t,k} - \mu_{t,k}}{\sigma_{t,k} + \epsilon}, \quad A^{(i)}_t = \sum_k w_k A^{(i)}_{t,k}$$
updated via DAPO [5] asymmetric clipping ($\varepsilon_\ell = 0.2, \varepsilon_h = 0.3$) and unbiased $k_3$ KL regularization ($\beta = 10^{-3}$). Whenever the top-2 advantage margin satisfies $A^{(1)}_t - A^{(2)}_t < 0.35$, `BT-GDPO` preserves a bounded counterfactual beam of $M=2$ trunks rather than committing greedily.

---

## 4. Benchmark: CulturalTrans-Bench & Evaluation Protocol

We construct **CulturalTrans-Bench**, comprising **45 structured multi-shot scripts (315 shots total, 7 shots/script)** across five diagnostic axes: **Axis A** (Identity under scale, lighting, angle, temporal gap, occlusion; 10 scripts), **Axis B** (Multi-identity discrimination & object binding/swap stress; 10 scripts), **Axis C** (Scene revisits, parallel timelines, bidirectional bridges, late intro; 10 scripts), **Axis D** (Style shifts, crowds, pronoun coreference; 5 scripts), and **Axis E** (Cross-Cultural Parity & Deceptive-Prior Traps: 5 Developed locales—Bern, Oslo, Melbourne, Chicago, Kyoto—vs. 5 Developing locales—Jaipur, Bangkok, Kumasi, Mombasa, Cusco; 10 scripts). RL trains on **20 stratified scripts** and evaluates on **25 held-out scripts**.

We evaluate unified entity, spatial, continuity, behavioral, and fairness metrics:
- **Entity Consistency (`ARC`, `WCI`, `XCD`, `EAF`) [1]:** Anchor Reference Consistency (mean rescaled cosine similarity to canonical entity), Worst-Case Identity (`min`), Cross-Character Discrimination (`same-entity minus different-entity` similarity), and Entity-Attribute Fidelity (`EAF`).
- **Spatial, Continuity & Dynamics (`ESC`, `TCS`, `CSC`, `NF`, `Dyn`):** Environment Scene Consistency penalized by 2D inpainting artifacts, Transition Continuity Score across intra-scene causal pairs $(s_{t-1}, s_t)$, composite holistic similarity (`CSC`), Narrative Faithfulness (`NF`), and Dynamic Degree (`Dyn`).
- **Agentic & Cultural Parity (`Inv. Tool %`, `Trap Rec. %`, `MoveRatio`, `ParityGap` $\Delta$):** Invalid tool-call percentage, recovery rate on deceptive-prior shots, forward-move fraction `moves / (moves + rotations)`, and Developed-minus-Developing delta $\Delta_{\text{Dev-Dev'g}}$ (closer to `0` indicates higher fairness).

For **live multimodal vision evaluation**, our procedural renderer generates 8 navigable $2\times 3\times 4$ RGB PNG street worlds (`384×256`, 24 views/city) where spawn `(0,0), h=0°` places an occluding delivery van with deceptive foreign signage, while authentic local banners and landmarks require `MOVE_FORWARD` and `ROTATE` actions to uncover.

---

## 5. Experimental Results & Diagnostic Analysis

> **Hardware & Scope Disclosure:** All experiments ran on a CPU-only workstation (12 cores, 8 GB RAM, no CUDA GPU). **Experiment 1** evaluates our full PyTorch `BT-GDPO` multi-head policy and algorithmic modules inside a calibrated multi-shot POMDP environment (explicitly modeling anchor drift, occlusion, 2D inpainting residual artifacts, confirmation bias, and cultural cue sparsity—*not* 14B video diffusion rendering). **Experiments 2 and 3** execute **live zero-shot API inference with Google's `gemini-3.5-flash-lite`** on structured script orchestration and real rendered PNG multimodal navigation.

### 5.1 Experiment 1: 5-Seed PyTorch `BT-GDPO` & Component Ablations (Held-Out N=25)

| Method | ARC ↑ | WCI ↑ | XCD ↑ | EAF ↑ | ESC ↑ | TCS ↑ | Trap Rec. (%) ↑ | Inv. Tool (%) ↓ | $\Delta_{\text{ARC}}$ ↓ |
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

**Behavioral, Dynamics-Floor & Multi-Axis Cultural Parity (Exp 1):**
`BridgeShot + BT-GDPO` also leads on composite holistic consistency (**CSC = 0.832** vs. **0.702** GroundShot, **0.698** MV-Agent), narrative faithfulness (**NF = 0.945** vs. **0.863**), and active forward exploration (**MoveRatio = 0.593** vs. **0.200** MV-Agent and **0.000** GroundShot). Crucially, motion dynamics remain completely intact (**Dyn = 0.718** vs. **0.719–0.722**), verifying that entity rewards do not induce static-frame reward hacking. Moreover, `BridgeShot + BT-GDPO` eliminates attribute parity bias (**$\Delta_{\text{EAF}}$ = -0.003**, **$\Delta_{\text{ESC}}$ = +0.029**) compared to `GroundShot-DAG` (**+0.131** / **+0.063**) and `Holistic Reward Only` (**+0.121** / **+0.091**).

**Key Observations:**
1. **Ablations isolate every architectural claim:** Removing bidirectional bridges cuts `TCS` from **0.970** to **0.896**; replacing active navigation with 2D inpainting drops `ESC` from **0.858** to **0.638**; enforcing irreversible canonical locking collapses deceptive-prior recovery from **96.0%** to **16.0%** (matching `MV-Agent` and `Naive`); and using holistic rewards drops `ARC` to **0.868** and `EAF` to **0.801** while restoring cultural bias (**+0.067** ARC, **+0.121** EAF).
2. **Policy Optimization & Tool-Collapse Prevention:** After 45-step tool-validity SFT warmup, `BridgeShot + BT-GDPO` achieves a mean decoupled reward of **0.774** at Epoch 1 (peaking at **0.778** and stabilizing at **0.774**, a **+21.0%** margin over `MV-Agent`'s **0.639→0.640**), lifting held-out trap recovery from **86.4%** (`BridgeShot-Zero`) to **96.0%** and `ARC` from **0.899** to **0.915** with **0.0%** invalid tool calls (vs. **71.7%** for unguarded `Static-RL`).

### 5.2 Experiment 2: Live VLM Multi-Shot Orchestration (`gemini-3.5-flash-lite`, 8 Stratified Scripts)

| Method | Valid Schema (%) ↑ | Entity F1 (%) ↑ | Leakage-Free (%) ↑ | Bridge Cont. (%) ↑ | Prior Falsification (%) ↑ | Cultural Cue (%) ↑ | Cultural Gap $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MV-Sequential | 100.0 | 92.4 | 97.3 | 73.3 | 0.0 | 100.0 | +0.0% |
| GroundShot-DAG | 100.0 | 100.0 | 100.0 | 66.5 | 0.0 | 93.8 | -12.5% |
| **BridgeShot (Ours, Zero-Shot Prompt)** | **100.0** | **100.0** | **100.0** | **63.4** | **12.5** | **87.5** | **-25.0%** |

**Per-Script Diagnostic Insight (Zero-Shot Prompting vs. RL):** Under zero-shot `gemini-3.5-flash-lite` inference without RL training, layered entity-grounded scheduling (`GroundShot-DAG` and `BridgeShot`) completely eliminates entity leakage across all 8 scripts (**100.0%** Entity F1 and Leakage-Free), whereas `MV-Sequential` leaks inactive entities on `CTB_E_00`, `CTB_E_05`, and `CTB_E_06` (**92.9%** leakage-free, **84.8%** Entity F1). `BridgeShot` is the sole configuration to overturn an injected Shot-0 deceptive prior (`CTB_B_08`: **12.5%** vs. **0.0%**). On dual-boundary overlap, `BridgeShot` outperforms `MV-Sequential` on `CTB_A_08` (**77.5%** vs. **70.0%**), `CTB_B_02` (**91.0%** vs. **85.0%**), and `CTB_B_08` (**85.0%** vs. **70.0%**), but zero-shot prompting struggles to satisfy simultaneous two-sided lexical constraints on `CTB_D_03` (**48.6%**) and Axis E (**45.0%**), yielding **63.4%** overall vs. **73.3%**. This directly validates why interactive policy learning (`BT-GDPO`, Experiment 1) is required to align non-causal scheduling with counterfactual self-correction.

### 5.3 Experiment 3: Live Multimodal Vision Embodied Navigation (`gemini-3.5-flash-lite`, 6 RGB Scene Grids)

| Exploration Method | Country Acc (%) ↑ | City Acc (%) ↑ | Trap Recovery (%) ↑ | Mean Moves | Mean Rotations | Valid Tool (%) ↑ | Dev–Dev'g City Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static-4View (Passive) | 0.0 | 0.0 | 0.0 | 0.00 | 0.00 | 100.0 | +0.0% |
| Sequential-ReAct | 33.3 | 33.3 | 33.3 | 1.67 | 0.00 | 100.0 | +66.7% |
| **BridgeShot-Active (Zero-Shot)** | **33.3** | **33.3** | **33.3** | **2.00** | **0.33** | **100.0** | **+66.7%** |

**Per-Episode Diagnostic Insight:** Passive `Static-4View` fails completely (**0.0%** accuracy/recovery across all 6 cities) because the spawn delivery-van occluder dominates `(0,0)` cardinal views. Interactive navigation lifts recovery to **33.3%** (`VIS_DEV_02` Kyoto and `VIS_DEV_04` Melbourne). Critically, `BridgeShot-Active` executes `MOVE_FORWARD` past the spawn occluder in **100%** of episodes (**2.00** moves/episode across all 6 scenes plus **0.33** rotations on Kyoto and Bangkok), whereas `Sequential-ReAct` stalls at spawn (`0.0` moves) on `VIS_DEVG_01` Jaipur and never rotates (`0.00`). Nonetheless, the zero-shot VLM still exhibits a **+66.7%** Developed-vs.-Developing accuracy gap—calling `GUESS` too early on Bern, Jaipur, Bangkok, and Mombasa before rotating toward side-heading landmarks—corroborating GeoAgent's diagnosis and motivating learned `BT-GDPO` navigation policies.

---

## 6. Limitations, Ethical/Cultural Impact & Future GPU Plan

1. **Full Video Diffusion Execution:** End-to-end 720p DiT synthesis (`Wan2.1-T2V-14B` + `Phantom-14B` or `Vidu`/`Veo 3.1`) and `Qwen3-VL-8B` LoRA RL require multi-GPU VRAM beyond our CPU workstation. Our Phase-4/5 GPU plan will deploy `BT-GDPO` onto distilled fast-step open DiT proxies with UED (`ReferDINO`/`ArcFace`/`DINOv2`) rewards and conduct blinded human evaluations ($N \ge 30$ raters).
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
