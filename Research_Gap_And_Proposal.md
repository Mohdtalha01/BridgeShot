# Cross-Paper Research Gap Analysis & End-to-End PhD-Track Research Proposal

**Corpus Analyzed (from workspace `Video_Agent_VLm`):**
1. **GroundShot** (`2606.20799v1.pdf`): *GroundShot: Visually Consistent Multi-Shot Long Video Generation via Entity-Grounded Shot Scheduling* — Lai et al. (Zhejiang University, Fudan University, Baidu)
2. **GeoAgent** (`2608.29483v1.pdf`): *GeoAgent: Evaluating VLM Geolocalization Through Embodied Navigation* — Mukherjee et al. (KIIT Bhubaneswar, IIT Bhubaneswar)
3. **MV Agent** (`2609.30609v1.pdf`): *MV Agent: Multi-Agent Video Generation via Consistent Condition Construction and Shot-Level Policy Optimization* — Kong et al. (University of Exeter, Alibaba Group)

---

## Executive Synthesis: How These Three Papers Connect

At first glance, two papers in your folder (**GroundShot**, **MV Agent**) target *agentic multi-shot video generation*, while the third (**GeoAgent**) targets *embodied VLM geolocalization in Google Street View*. Together, however, they expose a **single unified bottleneck** in modern Vision-Language Model (VLM) agents operating across multi-step visual environments:

> **Current VLM agents suffer from a fundamental split between *non-causal reference management*, *causal sequential execution*, *embodied active spatial exploration*, and *policy optimization without confirmation-bias lock-in*.**

- **GroundShot** proves that generating shots in narrative order degrades entity identity from weak early anchors, so it **decouples generation order from narrative order** via a Quality-Aware DAG Scheduler and entity-level visual memory—**but it is completely training-free**, lacks causal cross-cut character-state transitions, and relies on artifact-prone 2D foreground-removal inpainting for locations.
- **MV Agent** tackles causal character-state continuity (Observer + 2-shot Transition agent), camera-traversal multi-view spatial libraries, and shot-level reinforcement learning (**Trunk-GDPO**)—**but is locked into strict narrative-order greedy rollouts**, trains *only* the prompt-writing Orchestrator while keeping spatial grounding and reference selection frozen, uses passive unguided camera traversal + holistic ViCLIP evaluation (which GroundShot proves hides entity identity drift), and relies on proprietary models (`Veo 3.1`, `Gemini 3.1 Pro`, `GPT-5.4`).
- **GeoAgent** steps back and evaluates VLMs *as sequential embodied explorers* navigating 3D visual environments under a bounded 8-action budget. Its controlled diagnostics reveal **why sequential VLM agents break**: (i) **severe anchor-induced confirmation bias** (once an early prior is wrong, even unlimited exploration with explicit self-reflection *worsens* error), (ii) **tool-calling collapse of RL-tuned static VLMs** (`Geo-R1 7B` fails to navigate in `99.8%` of rounds due to `87.1%` invalid tool calls), (iii) **passive/rotational exploration inefficiency** (goal-directed `MOVE_FORWARD` drives gains, whereas spinning in place hurts), and (iv) **50–103% performance disparities and stereotyping on non-Western/developing-region visual cues**.

Bridging these three papers creates an exceptionally strong, publishable **top-tier research paper** (CVPR / ICCV / ICLR / NeurIPS / AAAI) that significantly strengthens a PhD application.

---

## Part 1: Structured Comparison & Cross-Paper Gap Matrix

### 1.1 Side-by-Side Technical Comparison

| Dimension | **GroundShot** (`2606.20799v1`) | **MV Agent** (`2609.30609v1`) | **GeoAgent** (`2608.29483v1`) |
| :--- | :--- | :--- | :--- |
| **Core Paradigm** | Training-free agentic reference management + DAG shot reordering | Multi-agent typed condition construction + shot-level RL (`Trunk-GDPO`) | Embodied active visual navigation benchmark for VLMs (POMDP) |
| **Execution Order** | **Non-causal** (topological sort over $q_{\text{src}}(s_i, e)$; reordered back to narrative at end) | **Strictly sequential** narrative order ($t = 1 \dots T$) | **Sequential active exploration** (up to 8 actions + `GUESS`) |
| **Spatial / Scene Representation** | 2D foreground masking (ReferDINO) + instruction-following image inpainting; $\le 5$ auxiliaries | Pre-generated character-free camera-traversal clip $v^{\text{trav}}_b$, pixel-distance filter $\Delta \ge \delta$, VLM text indexing | Navigable 3D Google Street View panorama graph (`ROTATE`, `MOVE_FORWARD`, `LOOK_UP/DOWN`) |
| **Continuity Mechanism** | Entity identity anchor $r^*_e$ + auxiliary retrieval; **no explicit cross-cut action/state transition** | **Observer + Transition Agent** rendering 2-shot cut-bridge $\hat{I}_t$ from $f_{t-1}$ and $I^{\text{sp}}_t$ | Textual rolling context window of up to 5 prior observations |
| **Learning / Optimization** | **None** (zero RL; heuristic experience log $X$, fixed thresholds $\tau_{\min}=0.4$, canonical $\ge 0.85$) | **Partial RL**: `Qwen3-32B` LoRA Orchestrator only (`Trunk-GDPO`, $K=4$); all other agents frozen | **Evaluation only** (also exposes `Geo-R1 7B` static-RL collapse under multi-step tools) |
| **Failure Recovery** | Bounded retry loop with structured VLM critique (`1.20` calls/shot avg); keeps best failed clip | **Greedy irrevocable trunk**: $i^*_t = \arg\max_i A^{(i)}_t$; zero backtracking if early shot drifts | **Fails to recover** when initial prior is off ($d_1 = 2341\text{ km}$ vs. $847\text{ km}$); reflection worsens error |
| **Evaluation Protocol** | **GroundBench** (54 scripts / 309 shots): entity-grounded `ARC`, `WCI`, `XCD`, `EAF`, `ESC`, `FaceSim`, `CSC` | **ViMax-Bench** (35 stories) + 50 NarrativeQA novels: holistic ViCLIP (`CC`, `IC`, `GC`), LLM rubric (`NF` low: 2.57–2.82), pairwise human eval | **1,200 locations** / 100 cities / 5 tiers (46 developed, 54 developing): Haversine dist, `Cont/Country/City Acc`, `Improvement_k`, TF-IDF |
| **Dominant Limitation** | Lacks causal state continuity, 3D spatial grounding, and learned orchestration/retrieval policies | Locked in sequential drift; passive view sampling; non-entity-grounded metrics; single-module greedy RL; closed-API cost | Confirmation bias; tool-use collapse in RL-tuned VLMs; acute developed-vs-developing bias (50–103% error gap) |

---

### 1.2 Five Rigorous, Verifiable Research Gaps

#### Gap 1: The Scheduling–Continuity Dilemma (Non-Causal Anchors vs. Causal State Bridges)
- **Evidence from Papers:**
  - *GroundShot* demonstrates that generating in narrative order causes early weak appearances (e.g., wide establishing shots) to anchor downstream memory badly; reordering shots via DAG scheduling adds `+0.071 ARC` and `+0.054 WCI` (Table 2). However, because GroundShot generates Shot 3 before Shot 1 and Shot 2, it treats shots independently around static entity crops and **cannot enforce temporal/physical character-state transitions** across adjacent cuts.
  - *MV Agent* solves cross-cut continuity via its Observer and two-shot Transition Agent (`[f_{t-1}] || I_t^por || [I_t^sp] -> \hat{I}_t`), outperforming its own `Planned state only` ablation (`58.1%` human preference). Yet because it generates strictly in narrative order $t=1\dots T$, it remains vulnerable to the very early-anchor drift and memory aging GroundShot exposes (and MV Agent's own Long-story ViCLIP scores drop sharply from `0.5978` Medium GC to `0.5437` Long GC in Table 1).
- **The Unsolved Gap:** No existing video agent supports **Bidirectional Bridge-Conditioned Scheduling**—where canonical anchor shots are scheduled first (GroundShot) *and* intermediate narrative shots are synthesized as **two-sided boundary-value bridges** conditioned simultaneously on the *actual reached state* of Shot $t-1$ and the *target opening state* of an already-generated canonical Shot $t+1$.

#### Gap 2: Passive Spatial View Sampling & 2D Inpainting Artifacts vs. Active Embodied Spatial Exploration
- **Evidence from Papers:**
  - *GroundShot* creates location references by masking foreground entities and invoking a 2D instruction-following image editor to inpaint occluded backgrounds. Section 4.6 explicitly acknowledges failure modes: blocky regions, smeared textures, and **residual human silhouettes** being hallucinated into later shots; GroundShot's `ESC` (`0.670` Vidu / `0.688` Kling) actually trails `StoryMem` (`0.700`).
  - *MV Agent* improves layout stability via *Generative Spatial Anchoring*, yet its Spatial Grounding agent uses an **open-loop, passive traversal clip** $v^{\text{trav}}_b$, greedily deduplicates frames using a naive pixel-space distance threshold $\Delta(f, u) \ge \delta$, and relies on a zero-shot LLM $\Lambda(\kappa_t, \{c_{b,m}\})$ to match text descriptions to camera framings.
  - *GeoAgent* proves empirically in 3D navigable worlds that **passive multi-view grids (4-view / 8-view) and undirected exploration significantly underperform goal-directed embodied navigation**: active navigation improves Gemini 3.0 Flash city accuracy by `+26.8%` relative (`39.5% -> 50.1%`, median distance `118.5 km -> 5.0 km`), and every functioning agent beats random walk by `+466 to +1,079 km` (Table 4), specifically driven by `MOVE_FORWARD` actions rather than passive in-place rotations (`Llama 4 Scout` spins `6.14` rotations vs. `0.41` moves and degrades below its 4-view baseline).
- **The Unsolved Gap:** Multi-shot video agents lack an **Embodied Active Spatial Explorer**—an agent that actively executes goal-directed camera trajectories (`MOVE`, `ROTATE`, `TILT`, `ZOOM`) over a scene proxy to inspect occluded geometry and capture target-framing-matched, artifact-free spatial anchors on demand, rather than relying on passive traversal clips or 2D background inpainting.

#### Gap 3: Anchor-Induced Confirmation Bias & Irreversible Greedy Rollouts
- **Evidence from Papers:**
  - *GeoAgent* uncovers a striking cognitive failure in sequential VLM agents (Section 4.1, Appendix B & E): exploration works when initial hypotheses are roughly correct (median $d_1 = 847\text{ km}$), but **when initial priors are wrong (median $d_1 = 2,341\text{ km}$, $\beta = -0.43, p < 0.001$), VLMs fail to self-correct**. On incorrect rounds, Gemini 3.0 Flash collapses past action 5, and **removing the 8-action cap with explicit self-reflection prompts actually worsens mean distance** for GPT-5 Mini (`900.0 -> 1218.4 km`) and Llama 4 Scout (`1779.5 -> 3136.5 km`) while increasing API costs `30x–56x`!
  - The exact same confirmation-bias trap appears in both video-agent architectures:
    - *GroundShot* commits the first candidate passing `q >= 0.85` as a permanent, un-overwritable canonical reference $r^*_e$, and if retries fail, keeps the highest-scoring flawed clip; subsequent VLM critique operates in-context without counterfactual falsification.
    - *MV Agent*'s `Trunk-GDPO` advances **only a single greedy winner** per shot ($i^*_t = \arg\max_i A^{(i)}_t$, Eq. 4) with **zero backtracking**. Any hallucinated object or state distortion in shot $t$ is written into the Observer's continuity memory and permanently corrupts shots $t+1 \dots T$.
- **The Unsolved Gap:** There is no **hypothesis-falsifying, counterfactual belief-state mechanism** or **bounded-beam backtracking RL** for VLM visual agents to detect conflicting visual evidence, overturn bad early anchors, and recover from off-trajectory priors without incurring unconstrained action costs.

#### Gap 4: Tool-Calling Collapse & Fragmented Optimization in Agentic Multimodal RL
- **Evidence from Papers:**
  - *GeoAgent* (Appendix I, Table 12) demonstrates a critical RL warning: **`Geo-R1 7B`**, a model explicitly RL-fine-tuned for static cross-view geospatial reasoning, outperforms Claude Haiku 4.5 on static 8-view (`2154.4 km` vs. `2603.2 km`)—yet **collapses catastrophically in embodied tool-calling (`87.1%` unparseable actions, `99.8%` rounds with zero navigation)**, degrading below random walk. Static reasoning RL destroys multi-step interactive agency.
  - Meanwhile, *GroundShot* uses **zero learned policies** (relying entirely on GPT-4o/4.1 heuristics), and *MV Agent* freezes the Screenwriter, Spatial Grounding agent, Observer, and Transition agent—**training only the text-prompting Orchestrator** via `Trunk-GDPO` while keeping reference selection, scheduling, and spatial view querying untrained.
- **The Unsolved Gap:** No framework jointly optimizes **tool-grounded VLM action policies** (spatial navigation + scheduling + reference selection + prompt orchestration) inside an **entity-grounded, multi-reward RL loop** with verifiable format/schema preservation so the agent learns *where to look, which order to synthesize, and which conditions to pass* without tool-call degradation.

#### Gap 5: Metric–Reward Misalignment & Cultural / Long-Tail Grounding Bias
- **Evidence from Papers:**
  - *MV Agent* trains and evaluates primarily using holistic shot-level ViCLIP similarity (`CC`, `IC`, `GC`) and coarse VLM counting (`q^+ / (q^+ + q^-)`), plus suffers low narrative faithfulness (`NF = 2.57–2.82 / 5.0`). *GroundShot* proves empirically (Table 1 & Section 4.3) that whole-frame/holistic metrics (`CSC`, `ESC`) **fail to detect character identity drift and identity swaps** (e.g., `StoryMem` achieves the highest `ESC=0.700` and strong `CSC=0.656`, yet scores poorly on entity-grounded `ARC=0.314` and `FaceSim=0.368`).
  - *GeoAgent* (Section 4.2–4.3, Appendix H & L) exposes a severe **50–103% Haversine performance bias favoring developed regions** (`-627` to `-1,194 km` bootstrap delta) even though developing-region imagery is statistically *newer* (`2.51` vs. `3.09` years, $p=0.034$) and *higher quality* ($p=0.030$). Models confuse non-Western regions (Thailand vs. Vietnam `23%`/`18%`) and lack fine-grained entity/architectural vocabulary (`<26%` Tier-5 city accuracy). Multi-shot video benchmarks (`GroundBench`, `ViMax-Bench`) completely ignore regional/cultural diversity and fine-grained non-Western grounding!
- **The Unsolved Gap:** Agentic video RL rewards must be **entity-grounded and continuity-aware** (optimizing `ARC`, `XCD`, `EAF`, and `Transition Continuity` rather than holistic ViCLIP alone), and benchmarks must audit **cross-cultural / underrepresented long-tail fidelity** alongside structural editing challenges.

---

## Part 2: End-to-End PhD Research Proposal

### Title
**BridgeShot: Active Spatial Grounding and Counterfactual Bidirectional RL for Self-Correcting Multi-Shot Video Agents**

*(Target Publication Venues: **CVPR / ICCV / ICLR / NeurIPS** main conference; or **ICCV/CVPR Workshop + arXiv preprint** as a fast-track milestone for PhD applications)*

---

### 1. Problem Statement & Core Research Questions

Given a multi-shot narrative script $S = \{s_1, \dots, s_T\}$ and optional global style specification $C$, synthesize a coherent video sequence $V = \{v_1, \dots, v_T\}$ using a frozen or black-box reference-conditioned video generator $G(p_t, C_t)$ such that recurring **entity identities** (characters, objects), **3D spatial layouts** (environments under changing viewpoints), and **causal cross-cut state transitions** remain consistent across long horizons ($8\text{–}16+$ shots) and culturally diverse settings, without human intervention.

We investigate four focused Research Questions:
- **RQ1 (Bidirectional Scheduling & Continuity):** Can a unified *Canonical-First + Bidirectional Bridge* scheduler eliminate the trade-off between early-anchor protection (*GroundShot*) and causal state transitions (*MV Agent*)?
- **RQ2 (Active Embodied Spatial Grounding):** Does active, goal-directed camera exploration over a scene proxy (*GeoAgent*-style POMDP policy) outperform passive traversal clips (*MV Agent*) and 2D foreground-removal inpainting (*GroundShot*) on scene consistency (`ESC`) and camera-framing alignment?
- **RQ3 (Breaking Confirmation Bias via Counterfactual RL):** Can a **Belief-Tracked Uncertainty Critic** coupled with **Beam-Trunk GDPO** ($M=2$ candidate trunks + reversible canonical promotion) overcome sequential confirmation bias and prevent tool-calling collapse (`Geo-R1` failure mode) during multi-step VLM RL?
- **RQ4 (Entity-Grounded Rewards & Long-Tail Cultural Fairness):** Does training the multi-role VLM policy directly with entity-grounded (`ARC`, `XCD`, `EAF`) + transition-continuity rewards improve both automatic entity metrics and cross-cultural faithfulness over holistic ViCLIP-based or training-free agents?

---

### 2. Proposed Methodology (`BridgeShot` Architecture)

`BridgeShot` unifies four tightly coupled components around a frozen video generator $G$:

#### Component 1: Canonical-First DAG Scheduler with Two-Sided Transition Bridges
1. **Entity–State Dependency Parsing:** Extend GroundShot's script parser to extract not just per-shot entities $E_i$ and reference-quality scores $q_{\text{src}}(s_i, e)$, but also **causal state edges** $(s_{t-1} \to s_t)$ denoting continuous action, pose, or object-ownership dependency within a scene.
2. **Two-Phase Topological Execution Schedule ($\pi$):**
   - **Phase A (Anchor & Scene-Establisher Shots):** Topologically prioritize high-$q_{\text{src}}$ shots (close-ups / medium clear views) to establish canonical character & object anchors *and* verify spatial viewpoints via Component 2.
   - **Phase B (Causal Fill & Bridge Shots):** For narrative shots sitting *between* already-generated anchors (e.g., generating $s_2$ when $s_1$ and $s_3$ exist, or $s_t$ after $s_{t-1}$), construct **two-sided transition bridges**:
     - *Forward-only shot ($s_t$):* Uses standard cut transition $\hat{I}_t^{\text{open}}$ derived from $f_{t-1}$ (as in MV Agent).
     - *Bridge shot ($s_t$ between $s_{t-1}$ and pre-generated $s_{t+1}$):* Synthesizes **both** an opening anchor frame $\hat{I}_t^{\text{open}}$ (from $f_{t-1}$) and a closing target keyframe $\hat{I}_t^{\text{close}}$ (matching the opening state of $s_{t+1}$'s first frame $f^{\text{init}}_{t+1}$), passing ordered conditioning $C_t = [\hat{I}_t^{\text{open}}, \hat{I}_t^{\text{close}}] \parallel I_t^{\text{por}} \parallel [I_t^{\text{sp}}]$ (or first/last-frame conditioning supported natively by open generators like Wan2.1/Vidu).

#### Component 2: Embodied Active Spatial Explorer (Replacing Blind Traversal & 2D Inpainting)
Instead of GroundShot's 2D inpainting behind foreground masks or MV Agent's passive traversal clip $v^{\text{trav}}_b$:
1. **Interactive Scene Proxy & Camera Action Space:** For each unique environment $b$, initialize from a character-free base view $I_b$ (or fast feed-forward 3D/novel-view synthesis / short controllable camera-pan clip rendered into a navigable spherical/grid view graph $\mathcal{G}_b$, analogous to GeoAgent's topology).
2. **Embodied Exploration Policy ($\pi_{\text{nav}}$):** Given a target shot's camera specification $\kappa_t$ (shot size, heading, pitch, spatial target) and visibility requirements, a VLM explorer executes up to $B_{\text{nav}} \le 5$ bounded actions from $\{\text{MOVE\_FORWARD}, \text{ROTATE}(\theta), \text{LOOK\_UP/DOWN}, \text{ZOOM}, \text{CAPTURE\_ANCHOR}\}$ to actively move around occluders and acquire an exact, distortion-free reference view $I_{b, m^*_t}$.
3. **Hypothesis-Driven View Verification:** Grounded by GeoAgent's finding that forward movement outperforms blind rotation, we regularize $\pi_{\text{nav}}$ against redundant spinning and verify layout consistency via open-vocabulary object/landmark grounding (ReferDINO + DINOv2) rather than pixel-thresholding $\Delta \ge \delta$ alone.

#### Component 3: Belief-State Memory & Reversible Canonical Promotion (Anti-Confirmation Bias)
To eliminate the confirmation bias documented in GeoAgent (`d1 -> dk` divergence) and GroundShot's irreversible canonical lock-in:
1. **Structured Belief State (Not Raw Rolling History):** Replace GeoAgent's 5-turn raw observation window and MV Agent's append-only text memory with an explicit structured dictionary tracking: (a) *Active Entity Hypotheses*, (b) *Evidence Support vs. Contradiction Counts*, and (c) *Calibration Confidence*.
2. **Provisional-to-Canonical Promotion:** Instead of permanently locking the very first candidate with $q \ge 0.85$ (*GroundShot*), keep a **provisional top-2 anchor buffer**. If a later high-quality shot exhibits higher cross-shot consensus (mean similarity to other occurrences + attribute alignment `EAF`), allow a **one-time gated anchor upgrade** before downstream locking.
3. **Uncertainty-Triggered Falsification Probe:** When the VLM Critic detects high variance or attribute contradiction across shots (e.g., conflicting clothing/background cues), it emits an explicit **falsification query** forcing Component 2 or Component 1 to retrieve a counter-view or trigger a clean branch rather than rationalizing the error in-context.

#### Component 4: Entity-Grounded Beam-Trunk GDPO (`BT-GDPO`) with Tool-Validity Preservation
We extend MV Agent's `Trunk-GDPO` in three decisive ways:
1. **Bounded Beam-Trunk Exploration ($M=2$ trunks) Instead of Greedy Rollout:** At high-uncertainty shots (detected by low advantage margin $A^{(1)}_t - A^{(2)}_t < \tau_{\text{margin}}$), `BT-GDPO` retains the top $M=2$ candidate states rather than committing greedily to $i^*_t$. If downstream shot $t+1$ collapses in entity/continuity consistency, the policy backtracks to the alternate trunk branch at $t$—directly training recovery from early mistakes!
2. **Unified Action-Conditioned Policy (Beyond Prompt-Only RL):** Using a **single open-weights VLM backbone (`Qwen2.5-VL-7B` or `Qwen3-VL-8B` with LoRA)** via structured JSON tool-calling modes, we jointly optimize:
   - Shot scheduling tie-breaking & repair decisions,
   - Embodied spatial navigation actions (`Component 2`), and
   - Condition construction & prompt composition (`Component 4`).
   - **Preventing Geo-R1 Tool Collapse:** We enforce constrained grammar/JSON schema decoding + a dedicated multi-turn **tool-validity & recovery pre-SFT warmup** before RL, plus a non-saturating format reward $r_{\text{fmt}}$ and invalid-action penalty—guaranteeing `<1%` invalid tool calls (eliminating Geo-R1's `87.1%` failure rate).
3. **Entity-Grounded + Continuity + Faithfulness Multi-Reward Decoupling:**
   Following GDPO's decoupled group normalization across $K=4$ candidates per shot state:
   $$A^{(i)}_{t,k} = \frac{r^{(i)}_{t,k} - \mu_{t,k}}{\sigma_{t,k} + \epsilon}, \quad A^{(i)}_t = \sum_{k \in \mathcal{K}} w_k A^{(i)}_{t,k}$$
   with five decoupled reward signals:
   - $r_{\text{fmt}}$ (`0.10`): Valid structured JSON & legal tool-call schema;
   - $r_{\text{ent}}$ (`0.30`): **Entity-grounded consistency** (ReferDINO-cropped ArcFace + DINOv2 similarity to canonical memory + multi-identity separation margin `XCD`);
   - $r_{\text{attr}}$ (`0.20`): **Entity-Attribute Fidelity (`EAF`)** + expected entity count check;
   - $r_{\text{cont}}$ (`0.25`): **Bidirectional Cross-Cut State Continuity** (pose/position/lighting transition smoothness across $f_{t-1} \to v_t$ and $v_t \to f_{t+1}^{\text{init}}$);
   - $r_{\text{sem}}$ (`0.15`): Script action & narrative faithfulness (`NF`) + aesthetic/physics plausibility.

---

### 3. Unified Benchmark Design: `CulturalTrans-Bench`

To fix the blind spots across `GroundBench`, `ViMax-Bench`, and `GeoAgent`, we propose a diagnostic benchmark combining their strengths:
- **Base Corpus:** Retain `GroundBench` (54 scripts / 309 shots across Axes A–D) and `ViMax-Bench` (35 medium/long stories) for direct apple-to-apple comparison.
- **New Axis E — Cross-Cultural & Embodied Transition Stress Suite (30 new scripts, ~240 shots):**
  - Stratified across **Western/Developed** vs. **Global South / Tier-4–5 under-represented locales** (inspired directly by GeoAgent's UN M49 & UNCTAD design: e.g., South/Southeast Asian markets, West/East African streetscapes, Latin American neighborhoods, East Asian non-capital cities), testing non-Western attire, architecture, signage, and multi-angle street revisits.
  - Explicit **Bidirectional Bridge Scripts** (requiring a wide-shot revisit to match an anchor close-up generated out-of-order) and **Ambiguous Prior Traps** (scripts where Shot 1 intentionally obscures a character/setting to test whether agents self-correct vs. suffer confirmation bias).
- **Unified Metrics:**
  - *Entity-Level:* `ARC`, `WCI`, `XCD`, `EAF`, `FaceSim` (GroundBench UED);
  - *Spatial & Continuity:* `ESC` (background consistency), `Transition Continuity Score (TCS)` (frame-boundary pose/layout alignment), `STQ`, `NF`;
  - *Agentic Efficiency & Bias:* `Generations/Shot`, `Nav Action Efficiency`, `Invalid Tool Call %`, and **$\Delta_{\text{Dev-Dev'g}}$ Cultural Parity Gap** (analogous to GeoAgent Figure 4).

---

### 4. End-to-End Execution & Compute-Feasible Implementation Plan (M.Tech -> PhD)

A crucial strength for a PhD application is **reproducibility without needing proprietary API clusters**:

| Phase | Timeline | Key Engineering & Research Milestones | Compute / Stack |
| :--- | :--- | :--- | :--- |
| **Phase 1: Unified Reproduction & Diagnostic Audit** | Weeks 1–4 | Reproduce `GroundShot` open-source stack (`Wan2.1-T2V-14B` + `Phantom-14B` + `ReferDINO`), `GeoAgent` error logger, and `ViMax`/`MV Agent` baseline logic on `GroundBench` + `ViMax-Bench`. Log exact failure breakdown (entity drift vs. cut-discontinuity vs. 2D inpainting artifacts vs. cultural drop). | 1–2x A100/RTX 4090/5090 GPUs; open-source models only (`Wan2.1`, `Phantom-14B`, `Qwen2.5-VL-7B`). |
| **Phase 2: Training-Free `BridgeShot-Zero` Prototype** | Weeks 5–8 | Implement **Bidirectional Bridge Scheduling** (Component 1), **Embodied Active Spatial Explorer** over generated camera-traversal graphs (Component 2), and **Provisional Belief Memory** (Component 3). Validate pure architectural gains before any RL training! | Same inference stack; yields strong standalone ablation baseline (`BridgeShot w/o RL`). |
| **Phase 3: Dataset Curation & Tool-Safe SFT Warmup** | Weeks 9–11 | Construct `CulturalTrans-Bench` (Axis E + Bridge splits). Generate ~2k synthetic multi-turn trajectories using structured JSON grammars to warm up `Qwen2.5-VL-7B` / `Qwen3-VL-8B` LoRA, verifying `<1%` invalid tool calls (preventing `Geo-R1` collapse). | Single-node LoRA SFT (low VRAM with 4-bit/bf16 DeepSpeed/PEFT). |
| **Phase 4: `BT-GDPO` Post-Training & Async Optimization** | Weeks 12–16 | Train the unified VLM agent LoRA with **Beam-Trunk GDPO** ($K=4, M=2$) using cheap entity-grounded local judges (`ReferDINO` + `ArcFace` + `DINOv2` + `CLIP` + compact VLM critic) instead of expensive proprietary APIs (`Veo 3.1` / `Gemini 3.1 Pro`). Optionally validate generalization on 1 commercial backend (`Kling` or `Vidu`) on the final test split. | Asynchronous sampling & LoRA updates; offline cached traversal graphs to cut render overhead by ~3–4x. |
| **Phase 5: Comprehensive Evaluation, Human Study & Paper Writing** | Weeks 17–22 | Run full comparisons vs. `HoloCine`, `StoryMem`, `MultiShotMaster`, `GroundShot`, and `MV Agent` (same-backend & cross-backend). Conduct blinded human evaluation (N >= 30 raters across identity, transition continuity, text faithfulness, cultural accuracy). Draft paper + release code/benchmark on GitHub/HuggingFace. | Overleaf LaTeX, public repo, arXiv preprint ready for PhD application deadlines. |

---

### 5. Expected Baselines, Ablations & Success Criteria

- **Baselines (Same-Backend & SOTA):**
  - Monolithic / Memory baselines: `HoloCine`, `MultiShotMaster-14B`, `StoryMem`, `Wan2.1+Phantom Naive`.
  - Agentic SOTA baselines: `GroundShot` (reordered, no transition continuity, 2D inpainting, no RL), `ViMax`, and `MV Agent` (sequential, passive traversal, greedy `Trunk-GDPO`).
- **Critical Ablation Table (Must-Have for Top Venues):**
  1. `BridgeShot` vs. `w/o Bidirectional Bridges` (isolates Component 1 over GroundShot).
  2. `BridgeShot` vs. `2D Inpainting (GroundShot)` vs. `Passive Pixel-Threshold Traversal (MV Agent)` (isolates Component 2's active spatial exploration).
  3. `BridgeShot` vs. `Irreversible Canonical Lock` vs. `No Falsification Critic` (isolates Component 3 against confirmation bias).
  4. `BT-GDPO (M=2)` vs. `Greedy Trunk-GDPO (M=1)` vs. `Episode-level RL` vs. `w/o Tool-SFT Warmup` vs. `ViCLIP-only Reward` (isolates Component 4 & proves Geo-R1 tool collapse is solved).
- **Quantitative Target Outcomes (Expected):**
  - Beat `GroundShot` on `ARC` (`>0.40` on open-source `Phantom` vs. `0.376`) and significantly surpass `GroundShot` on `ESC` (`>0.68` vs. `0.634` Phantom / `0.670` Vidu, closing/beating `StoryMem`'s `0.700`) and `Transition Continuity (TCS)`.
  - Beat `MV Agent` on both entity-grounded `ARC/XCD/WCI` and Long-video ViCLIP (`GC > 0.5689`) while cutting `Invalid Tool Calls` from `Geo-R1`'s `87.1%` to `<0.5%`.
  - Reduce the **Developed vs. Developing parity gap** on Axis E by `>30%` relative to training-free baselines.

---

### 6. Key Risks & Mitigations

| Risk | Why It Matters | Concrete Mitigation |
| :--- | :--- | :--- |
| **Generator Ceiling / Compute Cost of RL** | Rendering $K=4$ clips/shot with `14B` DiT models is slow (MV Agent used 8 GPUs + Veo 3.1). | Train `BT-GDPO` using **distilled/fast-step open models** (`Wan2.1-1.3B` / `4-step DMD` or cached keyframe-to-video proxies during RL exploration) and evaluate zero-shot transfer to `14B` / `Vidu`. |
| **Dual-Boundary Bridge Over-Constraining** | Conditioning a shot on *both* $f_{t-1}$ and $f_{t+1}^{\text{init}}$ can cause unnatural "morphing" if narrative time jumped. | Gate bidirectional bridges strictly by **intra-scene causal edges** predicted by the parser; cross-scene cuts revert to anchor-only conditioning. |
| **Reward Hacking on `ReferDINO`/`ArcFace`** | Policy could learn to prompt static front-facing passport-like shots to maximize `ARC` while killing dynamics (`Dyn.`). | Pair `ARC/EAF` with a **VBench Dynamic-Degree / Motion Floor** and transition-continuity term inside decoupled GDPO normalization so zero-motion hacks receive zero advantage. |

---

### 7. Positioning This Proposal for Your PhD Application

When presenting this in your **Statement of Purpose (SoP)**, **Research Proposal PDF**, or **Faculty Outreach Emails**, highlight three things PhD admissions committees look for:
1. **Sharp Cross-Subfield Synthesis:** You didn't merely read three papers—you connected *agentic multi-shot video synthesis* (`GroundShot`, `MV Agent`) with *diagnostic embodied VLM failure analysis* (`GeoAgent`), proving that confirmation bias and tool-collapse are **shared structural bottlenecks** across embodied navigation and generative orchestration.
2. **Principled Formulations over Prompt Engineering:** Instead of proposing "another multi-agent prompt pipeline," you propose **Bidirectional DAG-Bridge Scheduling**, **POMDP Active View Exploration**, and **Beam-Trunk GDPO with Entity-Grounded Decoupled Rewards**.
3. **Compute Realism & First-Author Ownership:** The open-source stack (`Wan2.1 + Phantom-14B + Qwen-VL LoRA`) plus a concrete 22-week milestone plan shows faculty you can execute independently from day one—even before landing a flagship conference acceptance, **Phase 1 + Phase 2 (`BridgeShot-Zero` + `CulturalTrans-Bench`)** already produces a strong workshop/arXiv preprint to cite on your PhD application.
