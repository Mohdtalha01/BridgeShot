"""Beam-Trunk GDPO (BT-GDPO) Policy Network & Decoupled Multi-Reward RL Trainer in PyTorch."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Discrete action tuple indices for multi-head policy:
# Head 0 (Prompt & Condition strategy): 0=text_only, 1=canonical_plus_bridge, 2=strict_anchor_refocus, 3=dense_bridge_plus_aux
# Head 1 (Spatial Exploration strategy): 0=stay_2d_inpaint, 1=blind_traversal, 2=active_move_explore, 3=active_explore_zoom
# Head 2 (Belief & Verification action): 0=greedy_commit, 1=falsification_probe, 2=provisional_upgrade_probe
# Head 3 (Tool-Schema token validity head): 0=valid_json_schema, 1=malformed_pipe_copy (Geo-R1 failure mode)


class AgentPolicyNet(nn.Module):
    """Lightweight multi-head actor network for joint condition construction, active spatial
    exploration, belief falsification, and tool-schema compliance.
    """

    def __init__(self, state_dim: int = 12, hidden_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head_cond = nn.Linear(hidden_dim, 4)
        self.head_nav = nn.Linear(hidden_dim, 4)
        self.head_belief = nn.Linear(hidden_dim, 3)
        self.head_tool = nn.Linear(hidden_dim, 2)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        h = self.backbone(state)
        return (
            self.head_cond(h),
            self.head_nav(h),
            self.head_belief(h),
            self.head_tool(h),
        )

    def sample_action(
        self, state: torch.Tensor, greedy: bool = False
    ) -> Tuple[Tuple[int, int, int, int], torch.Tensor, torch.Tensor]:
        logits_tuple = self.forward(state)
        actions: List[int] = []
        log_probs: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        for logits in logits_tuple:
            lp = F.log_softmax(logits, dim=-1)
            probs = torch.exp(lp)
            if greedy:
                act = torch.argmax(logits, dim=-1)
            else:
                act = torch.multinomial(probs, num_samples=1).squeeze(-1)
            actions.append(int(act.item()))
            log_probs.append(lp.gather(-1, act.unsqueeze(-1)).squeeze(-1))
            entropies.append(-(probs * lp).sum(dim=-1))
        return (
            (actions[0], actions[1], actions[2], actions[3]),
            torch.stack(log_probs).sum(),
            torch.stack(entropies).mean(),
        )

    def evaluate_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute total log-prob and KL helper log-probs over batch [B, 4]."""
        logits_tuple = self.forward(states)
        total_lp = torch.zeros(states.shape[0], device=states.device)
        all_logp_list = []
        for idx, logits in enumerate(logits_tuple):
            lp = F.log_softmax(logits, dim=-1)
            all_logp_list.append(lp)
            chosen = actions[:, idx].unsqueeze(-1)
            total_lp = total_lp + lp.gather(1, chosen).squeeze(-1)
        return total_lp, torch.cat(all_logp_list, dim=-1)


def decoupled_gdpo_advantages(
    reward_matrix: np.ndarray,
    weights: Dict[str, float],
    component_names: List[str],
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact GDPO group-reward-decoupled normalization across K candidates [K, C].

    Each reward component k is normalized independently across the K group candidates before
    weighted aggregation, preventing large-scale components from drowning out small-scale signals
    and safely assigning zero advantage to tied components.
    """
    k_cnt, _ = reward_matrix.shape
    total_adv = np.zeros(k_cnt, dtype=np.float64)
    w_sum = 0.0
    for c_idx, name in enumerate(component_names):
        w = weights.get(name, 0.0)
        if w <= 0.0:
            continue
        col = reward_matrix[:, c_idx]
        std = float(np.std(col))
        if std < eps:
            norm_col = np.zeros_like(col)
        else:
            norm_col = (col - float(np.mean(col))) / (std + eps)
        total_adv += w * norm_col
        w_sum += w
    if w_sum > 0:
        total_adv /= w_sum
    return total_adv


@dataclass
class CandidateRollout:
    state_vec: np.ndarray
    action_tuple: Tuple[int, int, int, int]
    behavior_logp: float
    rewards: Dict[str, float]
    next_trunk_score: float


class BeamTrunkGDPOTrainer:
    """Trains AgentPolicyNet via SFT tool-validity warmup + Beam-Trunk GDPO RL."""

    REWARD_KEYS = ["fmt", "ent", "attr", "cont", "sem"]

    def __init__(
        self,
        state_dim: int = 12,
        lr: float = 2e-3,
        eps_low: float = 0.2,
        eps_high: float = 0.3,
        kl_beta: float = 1e-3,
        beam_width: int = 2,
        margin_threshold: float = 0.35,
        reward_weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.policy = AgentPolicyNet(state_dim=state_dim)
        self.ref_policy = copy.deepcopy(self.policy)
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=1e-4)
        self.eps_low = eps_low
        self.eps_high = eps_high
        self.kl_beta = kl_beta
        self.beam_width = beam_width
        self.margin_threshold = margin_threshold
        self.reward_weights = reward_weights or {
            "fmt": 0.10,
            "ent": 0.30,
            "attr": 0.20,
            "cont": 0.25,
            "sem": 0.15,
        }

    def tool_sft_warmup(self, states: np.ndarray, steps: int = 40) -> float:
        """Warmup policy on schema-compliant tool outputs & base active policies (prevents Geo-R1 collapse)."""
        s_tensor = torch.tensor(states, dtype=torch.float32)
        n = s_tensor.shape[0]
        # Weakly supervised healthy priors: active explore + valid JSON schema
        t_cond = torch.where(s_tensor[:, 3] > 0.5, torch.tensor(3), torch.tensor(1))
        t_nav = torch.where(s_tensor[:, 2] > 0.4, torch.tensor(3), torch.tensor(2))
        t_belief = torch.where(s_tensor[:, 4] > 0.4, torch.tensor(1), torch.tensor(2))
        t_tool = torch.zeros(n, dtype=torch.long)  # 0 = valid JSON tool

        last_loss = 0.0
        for _ in range(steps):
            l0, l1, l2, l3 = self.policy(s_tensor)
            loss = (
                0.5 * F.cross_entropy(l0, t_cond)
                + 0.5 * F.cross_entropy(l1, t_nav)
                + 0.5 * F.cross_entropy(l2, t_belief)
                + 2.0 * F.cross_entropy(l3, t_tool)
            )
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()
            last_loss = float(loss.item())

        # Refresh reference policy after SFT warmup (MV Agent Eq. 5 keeps adapter reg around SFT base)
        self.ref_policy = copy.deepcopy(self.policy)
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        return last_loss

    def update_from_group(self, candidates: List[CandidateRollout]) -> Dict[str, float]:
        """Perform 1 clipped DAPO-style GDPO update over a group of K shot candidates."""
        return self.update_from_batch([candidates])

    def update_from_batch(self, groups: List[List[CandidateRollout]]) -> Dict[str, float]:
        """Perform 1 batched clipped DAPO-style GDPO update over multiple shot candidate groups."""
        valid_groups = [g for g in groups if len(g) >= 2]
        if not valid_groups:
            return {"loss": 0.0, "mean_reward": 0.0}

        all_states, all_actions, all_old_lp, all_adv, all_w_rewards = [], [], [], [], []
        for candidates in valid_groups:
            r_mat = np.array(
                [[c.rewards.get(k, 0.0) for k in self.REWARD_KEYS] for c in candidates],
                dtype=np.float64,
            )
            adv_np = decoupled_gdpo_advantages(r_mat, self.reward_weights, self.REWARD_KEYS)
            for c, a in zip(candidates, adv_np):
                all_states.append(c.state_vec)
                all_actions.append(c.action_tuple)
                all_old_lp.append(c.behavior_logp)
                all_adv.append(float(a))
                all_w_rewards.append(
                    sum(self.reward_weights[k] * c.rewards.get(k, 0.0) for k in self.REWARD_KEYS)
                )

        states = torch.tensor(np.stack(all_states), dtype=torch.float32)
        actions = torch.tensor(all_actions, dtype=torch.long)
        old_lp = torch.tensor(all_old_lp, dtype=torch.float32)
        adv = torch.tensor(all_adv, dtype=torch.float32)

        cur_lp, _ = self.policy.evaluate_actions(states, actions)
        with torch.no_grad():
            ref_lp, _ = self.ref_policy.evaluate_actions(states, actions)

        ratio = torch.exp(cur_lp - old_lp)
        clipped = torch.clamp(ratio, 1.0 - self.eps_low, 1.0 + self.eps_high)
        pg_loss = -torch.min(ratio * adv, clipped * adv).mean()

        log_r = ref_lp - cur_lp
        kl_k3 = (torch.exp(log_r) - log_r - 1.0).mean()
        loss = pg_loss + self.kl_beta * kl_k3

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        return {"loss": float(loss.item()), "mean_reward": float(np.mean(all_w_rewards))}

    def select_beam_trunks(
        self, candidates: List[CandidateRollout], advantages: np.ndarray
    ) -> Tuple[List[int], bool]:
        """Select primary trunk or bounded M=2 beam when advantage margin is small."""
        order = list(np.argsort(-advantages))
        if len(order) == 1 or self.beam_width <= 1:
            return [order[0]], False
        margin = float(advantages[order[0]] - advantages[order[1]])
        if margin < self.margin_threshold:
            return order[: self.beam_width], True
        return [order[0]], False
