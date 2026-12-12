"""Generate publication-quality figures from Experiment 1, 2, and 3 real JSON logs."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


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


def make_all_figures() -> None:
    os.makedirs("paper/figures", exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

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

    fig, ax = plt.subplots(figsize=(10.5, 3.55))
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
    plt.savefig("paper/figures/fig1_main_comparison.png", dpi=240)
    plt.close(fig)

    # --- Figure 2: RL Learning Curves & Ablations ---
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.45))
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
    axes[0].set_xlabel("RL Epoch (Post-SFT Warmup)")
    axes[0].set_ylabel("Mean Decoupled Reward")
    axes[0].set_xticks(epochs)
    axes[0].set_ylim(0.60, 0.82)
    axes[0].set_title("(a) PyTorch Policy Reward Across Epochs (5-Seed Avg)")
    axes[0].legend(loc="center right", frameon=True, fontsize=8.5)

    ablation_keys = [
        ("BridgeShot + BT-GDPO (Ours, Full)", "Full Model"),
        ("Ablation: w/o Bidirectional Bridges", "w/o Bridges"),
        ("Ablation: w/ 2D Inpaint (No Active Nav)", "w/ 2D Inpaint"),
        ("Ablation: w/ Irreversible Canonical Lock", "Irrev. Lock"),
        ("Ablation: Holistic Reward Only (No Entity RL)", "Holistic RL"),
    ]
    abl_names = [lbl for _, lbl in ablation_keys]
    abl_tcs = [summary[k]["TCS"]["mean"] for k, _ in ablation_keys]
    abl_rec = [summary[k]["RecoveryRatePct"]["mean"] / 100.0 for k, _ in ablation_keys]
    xa = np.arange(len(abl_names))
    b1 = axes[1].bar(xa - 0.18, abl_tcs, 0.35, label="TCS (Cut Continuity)", color="#55a868", edgecolor="black", linewidth=0.5)
    b2 = axes[1].bar(xa + 0.18, abl_rec, 0.35, label="Prior Recovery Rate", color="#c44e52", edgecolor="black", linewidth=0.5)
    _annotate_bars(axes[1], b1, fmt="{:.2f}", fontsize=7)
    _annotate_bars(axes[1], b2, fmt="{:.2f}", fontsize=7)
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(abl_names, rotation=12, ha="right")
    axes[1].set_ylim(0.0, 1.24)
    axes[1].set_title("(b) Component Ablations: Continuity & Bias Recovery")
    axes[1].legend(ncol=2, loc="upper center", frameon=True, fontsize=8.2)
    plt.tight_layout()
    plt.savefig("paper/figures/fig2_rl_and_ablations.png", dpi=240)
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
        w2 = 0.25
        cols = ["#7f7f7f", "#4c72b0", "#2ca02c"]
        for i, m in enumerate(m_list):
            vals = [res2[m]["aggregate_pct"][k] for k, _ in k_list]
            bars = ax.bar(x2 + (i - 1) * w2, vals, w2, label=m, color=cols[i], edgecolor="black", linewidth=0.5)
            _annotate_bars(ax, bars, fmt="{:.0f}", fontsize=6.5)
        ax.set_xticks(x2)
        ax.set_xticklabels([lbl for _, lbl in k_list], fontsize=8.5)
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 122)
        ax.set_title(f"Live VLM Orchestration ({e2['model']}, N={e2['num_scripts']})", fontsize=10)
        ax.legend(ncol=3, loc="upper center", frameon=True, fontsize=8)
        plt.tight_layout()
        plt.savefig("paper/figures/fig3_live_vlm_planning.png", dpi=240)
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
            _annotate_bars(axes[0], bars, fmt="{:.0f}", fontsize=6.2)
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
        _annotate_bars(axes[1], bm, fmt="{:.1f}", fontsize=6.5)
        _annotate_bars(axes[1], br, fmt="{:.2f}", fontsize=6.5)
        axes[1].set_xticks(xm)
        axes[1].set_xticklabels(["Static", "ReAct", "Active"], fontsize=8.5)
        axes[1].set_ylabel("Actions / Ep.")
        axes[1].set_ylim(0, 2.65)
        axes[1].set_title("(b) Exploration", fontsize=9.8)
        axes[1].legend(loc="upper left", frameon=True, fontsize=7.5)
        plt.tight_layout()
        plt.savefig("paper/figures/fig4_live_vlm_vision.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    make_all_figures()
    print("Generated all figures in paper/figures/")
