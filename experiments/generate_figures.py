"""Generate publication-quality figures from Experiment 1, 2, and 3 real JSON logs."""

from __future__ import annotations

import io
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image
import seaborn as sns

from benchmarks.visual_world_renderer import build_visual_navigation_episodes


def _annotate_bars(ax, bars, fmt: str = "{:.2f}", fontsize: int = 7):
    for b in bars:
        h = b.get_height()
        if h > 0.01:
            ax.annotate(
                fmt.format(h),
                xy=(b.get_x() + b.get_width() / 2.0, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
            )


def _generate_architecture_diagram() -> None:
    """Create a clean, publication-grade Figure 1 architecture overview of BridgeShot."""
    fig, ax = plt.subplots(figsize=(11.2, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#eef4fb", ec="#2c4a70", title_col="#1a2f4a", lw=1.4):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h - 5.1, body, ha="center", va="top", fontsize=7.2, color="#222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, col="#2c4a70", style="-|>", ls="-", lw=1.4, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style,
            mutation_scale=11,
            linewidth=lw,
            linestyle=ls,
            color=col,
            connectionstyle=f"arc3,rad={rad}",
        )
        ax.add_patch(arr)

    # Top title banner
    ax.text(
        50, 32.8,
        "BridgeShot Architecture: Bidirectional DAG Scheduling, Active Spatial Grounding, Provisional Belief Memory & BT-GDPO",
        ha="center", va="top", fontsize=9.6, fontweight="bold", color="#1a2f4a",
    )

    # Input script
    box(
        1.2, 17.5, 13.5, 12.2,
        "1. Input Script S",
        "T shots + style C\nEntities E, locales\nIntra-scene causal\nedges (s_{t-1}->s_t)",
        fc="#f6f7f9", ec="#555", title_col="#222",
    )

    # Component 1
    box(
        17.5, 17.5, 22.0, 12.2,
        "2. Bidirectional DAG Scheduler",
        "EntityStateParser: q_src(s_i, e)\nDAG cycle break: char > obj > loc\nTags: ANCHOR | CAUSAL_FWD |\nBIDIRECTIONAL_BRIDGE [I_open, I_close]",
        fc="#ebf3fc", ec="#2b5c8f", title_col="#1a3d66",
    )

    # Component 2
    box(
        42.3, 17.5, 21.5, 12.2,
        "3. Active Spatial Explorer",
        "POMDP view proxy (B_nav <= 5)\nMOVE_FORWARD, ROTATE, ZOOM\nUtility U(v, k_t) - lambda_spin\nAvoids 2D inpaint & blind clips",
        fc="#ecf7ef", ec="#2e7d32", title_col="#1b5e20",
    )

    # Component 3
    box(
        66.6, 17.5, 20.5, 12.2,
        "4. Belief-State Memory",
        "Support / contradiction counts\nFalsification probe if sim < 0.55\nGated top-2 canonical upgrade\nBreaks early confirmation bias",
        fc="#fff5ea", ec="#c66900", title_col="#8a4700",
    )

    # Component 5: Generator
    box(
        89.4, 17.5, 9.6, 12.2,
        "5. Video\nBackbone G",
        "Frozen DiT /\nVLM API\nCoherent\nshots v_t",
        fc="#f3eef9", ec="#6a3d9a", title_col="#4a237a",
    )

    # Bottom RL trainer spanning under 2, 3, 4
    box(
        17.5, 1.8, 69.6, 11.4,
        "6. Beam-Trunk GDPO (BT-GDPO) Multi-Head Policy pi_theta(a_cond, a_nav, a_belief, a_tool | s_t)",
        "Stage 1: Tool-Validity SFT Warmup (cross-entropy wt 2.0 on valid JSON -> 0.0% schema collapse vs. Geo-R1 71.7%-87.1%)\n"
        "Stage 2: Decoupled 5-Reward GDPO [fmt(0.10), ent(0.30), attr(0.20), cont(0.25), sem(0.15)] + DAPO Clipping (0.2, 0.3) + k3 KL\n"
        "Counterfactual Beam Search: Retains M=2 trunks whenever margin A^(1) - A^(2) < 0.35 for non-greedy recovery",
        fc="#fdf2f2", ec="#b71c1c", title_col="#7f0000", lw=1.5,
    )

    # Forward arrows top row
    arrow(15.0, 23.6, 17.2, 23.6)
    arrow(39.8, 23.6, 42.0, 23.6)
    arrow(64.1, 23.6, 66.3, 23.6)
    arrow(87.4, 23.6, 89.1, 23.6)

    # Bidirectional RL feedback arrows
    arrow(28.5, 13.5, 28.5, 17.2, col="#b71c1c", style="<|-|>")
    arrow(53.0, 13.5, 53.0, 17.2, col="#b71c1c", style="<|-|>")
    arrow(76.8, 13.5, 76.8, 17.2, col="#b71c1c", style="<|-|>")
    arrow(94.2, 17.2, 87.4, 7.5, col="#6a3d9a", ls="--", rad=-0.22)
    ax.text(
        94.8, 11.4, "5-Reward\nFeedback",
        ha="center", va="center", fontsize=6.8, color="#4a237a", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#d8c8eb", linewidth=0.6),
    )

    plt.tight_layout()
    plt.savefig("paper/figures/fig0_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _generate_visual_world_qualitative() -> None:
    """Render real multi-view RGB PNG trajectory samples from visual_world_renderer.py."""
    episodes = {ep.episode_id: ep for ep in build_visual_navigation_episodes()}
    samples = [
        ("VIS_DEV_02", "Developed: Kyoto\n(Prior: Taiwan)"),
        ("VIS_DEVG_01", "Developing: Jaipur\n(Prior: Morocco)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.65))
    for row_idx, (ep_id, row_title) in enumerate(samples):
        ep = episodes[ep_id]
        views = [
            ((0, 0), 0, "Spawn (0,0), h=0°\nDeceptive Van Occlusion"),
            ((0, 1), 0, "After MOVE_FORWARD (0,1)\nOccluder Cleared / Partial Cue"),
            (ep.target_pos, ep.target_heading, f"Target {ep.target_pos}, h={ep.target_heading}°\nAuthentic Local Landmark"),
        ]
        for col_idx, (pos, hdg, cap) in enumerate(views):
            ax = axes[row_idx, col_idx]
            img = Image.open(io.BytesIO(ep.view_images[(pos, hdg)]))
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#2c4a70" if col_idx == 2 else "#666")
                spine.set_linewidth(1.8 if col_idx == 2 else 0.9)
            ax.set_title(cap, fontsize=8.0, pad=3)
            if col_idx == 0:
                ax.set_ylabel(row_title, fontsize=8.2, fontweight="bold", labelpad=8)

    plt.suptitle(
        "Qualitative Embodied Navigation Trajectory on CulturalTrans-Bench Rendered Street Grids (384×256 PNGs)",
        fontsize=9.6, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("paper/figures/fig5_visual_world_qualitative.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_all_figures() -> None:
    os.makedirs("paper/figures", exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

    _generate_architecture_diagram()
    _generate_visual_world_qualitative()

    # --- Figure 1: Experiment 1 Multi-Seed Main Comparison ---
    with open("experiments/results/exp1_bt_gdpo_results.json", "r", encoding="utf-8") as f:
        e1 = json.load(f)
    summary = e1["summary"]

    main_methods = [
        ("Naive-Sequential", "Naive\nSeq."),
        ("Static-RL (No Tool Warmup / Geo-R1 Failure)", "Static-RL\n(No Warmup)"),
        ("GroundShot-DAG (Training-Free)", "GroundShot\n(DAG)"),
        ("MV-Agent (Trunk-GDPO M=1)", "MV-Agent\n(Trunk M=1)"),
        ("BridgeShot-Zero (Training-Free)", "BridgeShot\nZero"),
        ("BridgeShot + BT-GDPO (Ours, Full)", "BridgeShot\n+ BT-GDPO"),
    ]
    labels = [short for _, short in main_methods]
    metrics_to_plot = [
        ("ARC", "ARC (Entity)"),
        ("ESC", "ESC (Scene)"),
        ("TCS", "TCS (Transition)"),
        ("EAF", "EAF (Attribute)"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 3.35))
    x = np.arange(len(labels))
    width = 0.195
    palette = ["#4c72b0", "#dd8452", "#55a868", "#8172b3"]
    for idx, (m_key, m_label) in enumerate(metrics_to_plot):
        means = [summary[full][m_key]["mean"] for full, _ in main_methods]
        stds = [summary[full][m_key]["std"] for full, _ in main_methods]
        bars = ax.bar(
            x + (idx - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            label=m_label,
            color=palette[idx],
            edgecolor="black",
            linewidth=0.5,
        )
        _annotate_bars(ax, bars, fmt="{:.2f}", fontsize=6.5)
    ax.set_ylabel("Score (0 - 1)")
    ax.set_title("Multi-Shot Consistency & Transition Continuity on CulturalTrans-Bench (5 Seeds, N=25 Held-Out)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.48, 1.12)
    ax.legend(ncol=4, loc="upper left", frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig("paper/figures/fig1_main_comparison.png", dpi=260)
    plt.close(fig)

    # --- Figure 2: RL Learning Curves & Full 4-Metric Component Ablations ---
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.45), gridspec_kw={"width_ratios": [0.95, 1.35]})
    curves = e1["learning_curves"]
    epochs = np.arange(1, len(curves["BridgeShot + BT-GDPO (Ours, Full)"]) + 1)
    axes[0].plot(
        epochs,
        curves["BridgeShot + BT-GDPO (Ours, Full)"],
        marker="o",
        linewidth=2.2,
        color="#2ca02c",
        label="BridgeShot + BT-GDPO (M=2)",
    )
    axes[0].plot(
        epochs,
        curves["MV-Agent (Trunk-GDPO M=1)"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#1f77b4",
        label="MV-Agent Trunk-GDPO (M=1)",
    )
    for ep_i, val in zip(epochs, curves["BridgeShot + BT-GDPO (Ours, Full)"]):
        axes[0].annotate(f"{val:.3f}", (ep_i, val), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.2, color="#1b5e20")
    for ep_i, val in zip(epochs, curves["MV-Agent (Trunk-GDPO M=1)"]):
        axes[0].annotate(f"{val:.3f}", (ep_i, val), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=7.2, color="#1f4e79")
    axes[0].set_xlabel("RL Epoch (Post-SFT Warmup)")
    axes[0].set_ylabel("Mean Decoupled Reward")
    axes[0].set_xticks(epochs)
    axes[0].set_ylim(0.60, 0.82)
    axes[0].set_title("(a) PyTorch Policy Reward Across Epochs (5-Seed Avg)")
    axes[0].legend(loc="center right", frameon=True, fontsize=8.2)

    ablation_keys = [
        ("BridgeShot + BT-GDPO (Ours, Full)", "Full Model"),
        ("Ablation: w/o Bidirectional Bridges", "w/o Bridges"),
        ("Ablation: w/ 2D Inpaint (No Active Nav)", "w/ 2D Inpaint"),
        ("Ablation: w/ Irreversible Canonical Lock", "Irrev. Lock"),
        ("Ablation: Holistic Reward Only (No Entity RL)", "Holistic RL"),
    ]
    abl_names = [lbl for _, lbl in ablation_keys]
    abl_arc = [summary[k]["ARC"]["mean"] for k, _ in ablation_keys]
    abl_esc = [summary[k]["ESC"]["mean"] for k, _ in ablation_keys]
    abl_tcs = [summary[k]["TCS"]["mean"] for k, _ in ablation_keys]
    abl_rec = [summary[k]["RecoveryRatePct"]["mean"] / 100.0 for k, _ in ablation_keys]
    xa = np.arange(len(abl_names))
    bw = 0.195
    b_arc = axes[1].bar(xa - 1.5 * bw, abl_arc, bw, label="ARC (Entity)", color="#4c72b0", edgecolor="black", linewidth=0.5)
    b_esc = axes[1].bar(xa - 0.5 * bw, abl_esc, bw, label="ESC (Scene)", color="#dd8452", edgecolor="black", linewidth=0.5)
    b_tcs = axes[1].bar(xa + 0.5 * bw, abl_tcs, bw, label="TCS (Cut Cont.)", color="#55a868", edgecolor="black", linewidth=0.5)
    b_rec = axes[1].bar(xa + 1.5 * bw, abl_rec, bw, label="Trap Recovery", color="#c44e52", edgecolor="black", linewidth=0.5)
    _annotate_bars(axes[1], b_arc, fmt="{:.2f}", fontsize=6.0)
    _annotate_bars(axes[1], b_esc, fmt="{:.2f}", fontsize=6.0)
    _annotate_bars(axes[1], b_tcs, fmt="{:.2f}", fontsize=6.0)
    _annotate_bars(axes[1], b_rec, fmt="{:.2f}", fontsize=6.0)
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(abl_names, rotation=10, ha="right")
    axes[1].set_ylim(0.0, 1.24)
    axes[1].set_title("(b) Component Ablations Across Entity, Scene, Continuity & Recovery")
    axes[1].legend(ncol=4, loc="upper center", frameon=True, fontsize=7.6)
    plt.tight_layout()
    plt.savefig("paper/figures/fig2_rl_and_ablations.png", dpi=260)
    plt.close(fig)

    # --- Figure 3: Live Gemini VLM Orchestration (Exp 2) ---
    if os.path.exists("experiments/results/exp2_live_vlm_planning.json"):
        with open("experiments/results/exp2_live_vlm_planning.json", "r", encoding="utf-8") as f:
            e2 = json.load(f)
        res2 = e2["results"]
        m_list = ["MV-Sequential", "GroundShot-DAG", "BridgeShot"]
        k_list = [
            ("entity_f1", "Entity F1"),
            ("leakage_free", "Leakage-Free"),
            ("bridge_continuity", "Bridge Cont."),
            ("prior_falsified", "Prior Falsify"),
            ("cultural_grounding", "Cultural Cue"),
        ]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        x2 = np.arange(len(k_list))
        w2 = 0.26
        cols = ["#7f7f7f", "#4c72b0", "#2ca02c"]
        for i, m in enumerate(m_list):
            vals = [res2[m]["aggregate_pct"][k] for k, _ in k_list]
            bars = ax.bar(x2 + (i - 1) * w2, vals, w2, label=m, color=cols[i], edgecolor="black", linewidth=0.5)
            _annotate_bars(ax, bars, fmt="{:.1f}", fontsize=5.8)
        ax.set_xticks(x2)
        ax.set_xticklabels([lbl for _, lbl in k_list], fontsize=8.5)
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 122)
        ax.set_title(f"Live VLM Orchestration ({e2['model']}, N={e2['num_scripts']})", fontsize=10)
        ax.legend(ncol=3, loc="upper center", frameon=True, fontsize=8)
        plt.tight_layout()
        plt.savefig("paper/figures/fig3_live_vlm_planning.png", dpi=260)
        plt.close(fig)

    # --- Figure 4: Live Multimodal Vision Embodied Navigation (Exp 3) ---
    if os.path.exists("experiments/results/exp3_live_vlm_vision.json"):
        with open("experiments/results/exp3_live_vlm_vision.json", "r", encoding="utf-8") as f:
            e3 = json.load(f)
        res3 = e3["results"]
        m3 = ["Static-4View", "Sequential-ReAct", "BridgeShot-Active"]
        k3 = [
            ("country_acc_pct", "Country"),
            ("city_acc_pct", "City"),
            ("trap_recovery_pct", "Trap Rec."),
            ("valid_tool_pct", "Valid Tool"),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.85, 1.0]})
        x3 = np.arange(len(k3))
        w3 = 0.25
        cols = ["#d62728", "#ff7f0e", "#2ca02c"]
        for i, m in enumerate(m3):
            vals = [res3[m]["aggregate"][k] for k, _ in k3]
            bars = axes[0].bar(x3 + (i - 1) * w3, vals, w3, label=m, color=cols[i], edgecolor="black", linewidth=0.5)
            _annotate_bars(axes[0], bars, fmt="{:.1f}", fontsize=5.8)
        axes[0].set_xticks(x3)
        axes[0].set_xticklabels([lbl for _, lbl in k3], fontsize=8.5)
        axes[0].set_ylabel("Percentage (%)")
        axes[0].set_ylim(0, 125)
        axes[0].set_title(f"(a) Live Vision Nav (N={e3['num_episodes']})", fontsize=9.8)
        axes[0].legend(loc="upper left", frameon=True, fontsize=7.5)

        moves = [res3[m]["aggregate"]["mean_moves"] for m in m3]
        rots = [res3[m]["aggregate"]["mean_rotations"] for m in m3]
        xm = np.arange(len(m3))
        bm = axes[1].bar(xm - 0.16, moves, 0.32, label="MOVE", color="#1f77b4", edgecolor="black", linewidth=0.5)
        br = axes[1].bar(xm + 0.16, rots, 0.32, label="ROTATE", color="#aec7e8", edgecolor="black", linewidth=0.5)
        _annotate_bars(axes[1], bm, fmt="{:.2f}", fontsize=6.2)
        _annotate_bars(axes[1], br, fmt="{:.2f}", fontsize=6.2)
        axes[1].set_xticks(xm)
        axes[1].set_xticklabels(["Static", "ReAct", "Active"], fontsize=8.5)
        axes[1].set_ylabel("Actions / Ep.")
        axes[1].set_ylim(0, 2.65)
        axes[1].set_title("(b) Exploration", fontsize=9.8)
        axes[1].legend(loc="upper left", frameon=True, fontsize=7.5)
        plt.tight_layout()
        plt.savefig("paper/figures/fig4_live_vlm_vision.png", dpi=260)
        plt.close(fig)


if __name__ == "__main__":
    make_all_figures()
    print("Generated all figures in paper/figures/")
