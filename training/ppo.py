"""Custom Recurrent PPO + RND Exploration + Auxiliary Supervision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.raymem import ACTION_DIM, RayMemNet


class RunningMeanStd:
    """Welford running mean/variance tracker for reward/RND scaling."""

    def __init__(self, shape: tuple[int, ...] = (), eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = M2 / tot_count
        self.count = tot_count

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.var, 1e-6))


class RNDModule(nn.Module):
    """Random Network Distillation on fused features for novelty-based intrinsic exploration."""

    def __init__(self, input_dim: int, embed_dim: int = 64):
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.SiLU(),
            nn.Linear(128, embed_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, embed_dim),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        self.err_rms = RunningMeanStd()

    @torch.no_grad()
    def intrinsic_reward(self, fused: torch.Tensor) -> np.ndarray:
        t = self.target(fused)
        p = self.predictor(fused)
        mse = ((t - p) ** 2).mean(dim=-1).cpu().numpy()
        self.err_rms.update(mse)
        normed = mse / float(self.err_rms.std + 1e-6)
        return np.clip(normed, 0.0, 5.0).astype(np.float32)

    def predictor_loss(self, fused: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t = self.target(fused)
        p = self.predictor(fused.detach())
        return F.mse_loss(p, t)


@dataclass
class PPOConfig:
    rollout_steps: int = 128
    seq_len: int = 16
    num_minibatches: int = 4
    ppo_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    aux_coef: float = 0.25
    rnd_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03


class RecurrentRolloutBuffer:
    """Stores on-policy rollouts with GRU hidden states and spatial grids for recurrent chunk BPTT."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        gru_hidden_dim: int,
        use_grid: bool,
        grid_size: int = 32,
        grid_channels: int = 6,
    ):
        T, N = rollout_steps, num_envs
        self.T = T
        self.N = N
        self.use_grid = use_grid

        self.ray_distance = np.zeros((T, N, 64), dtype=np.float32)
        self.ray_hit_type = np.zeros((T, N, 64), dtype=np.int64)
        self.vitals = np.zeros((T, N, 17), dtype=np.float32)
        self.ent_features = np.zeros((T, N, 32, 5), dtype=np.float32)
        self.ent_type = np.zeros((T, N, 32), dtype=np.int64)
        self.ent_mask = np.zeros((T, N, 32), dtype=np.int8)

        self.prev_actions = np.zeros((T, N, ACTION_DIM), dtype=np.float32)
        self.actions = np.zeros((T, N, ACTION_DIM), dtype=np.float32)
        self.logprobs = np.zeros((T, N), dtype=np.float32)
        self.values = np.zeros((T, N), dtype=np.float32)
        self.rewards = np.zeros((T, N), dtype=np.float32)
        # done_before[t] = 1.0 if episode was reset right before step t
        self.done_before = np.zeros((T, N), dtype=np.float32)
        self.dones_after = np.zeros((T, N), dtype=np.float32)
        self.aux_targets = np.zeros((T, N, 2), dtype=np.float32)
        self.h_init = np.zeros((T, N, gru_hidden_dim), dtype=np.float32)
        if use_grid:
            self.grids = np.zeros((T, N, grid_channels, grid_size, grid_size), dtype=np.float16)
        else:
            self.grids = None

        self.advantages = np.zeros((T, N), dtype=np.float32)
        self.returns = np.zeros((T, N), dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        obs: dict[str, np.ndarray],
        prev_action: np.ndarray,
        action: np.ndarray,
        logprob: np.ndarray,
        value: np.ndarray,
        reward: np.ndarray,
        done_before: np.ndarray,
        done_after: np.ndarray,
        aux_target: np.ndarray,
        h_before: np.ndarray,
        grid_after_update: np.ndarray | None = None,
    ) -> None:
        t = self.ptr
        self.ray_distance[t] = obs["ray_distance"]
        self.ray_hit_type[t] = obs["ray_hit_type"]
        self.vitals[t] = obs["vitals"]
        self.ent_features[t] = obs["ent_features"]
        self.ent_type[t] = obs["ent_type"]
        self.ent_mask[t] = obs["ent_mask"]
        self.prev_actions[t] = prev_action
        self.actions[t] = action
        self.logprobs[t] = logprob
        self.values[t] = value
        self.rewards[t] = reward
        self.done_before[t] = done_before
        self.dones_after[t] = done_after
        self.aux_targets[t] = aux_target
        self.h_init[t] = h_before
        if self.grids is not None and grid_after_update is not None:
            self.grids[t] = grid_after_update.astype(np.float16)
        self.ptr += 1

    def compute_gae(self, last_value: np.ndarray, gamma: float, gae_lambda: float) -> None:
        last_gae = np.zeros(self.N, dtype=np.float32)
        for t in reversed(range(self.T)):
            if t == self.T - 1:
                next_non_terminal = 1.0 - self.dones_after[t]
                next_val = last_value
            else:
                next_non_terminal = 1.0 - self.dones_after[t]
                next_val = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values
        self.ptr = 0


def obs_numpy_to_torch(obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "ray_distance": torch.as_tensor(obs["ray_distance"], device=device, dtype=torch.float32),
        "ray_hit_type": torch.as_tensor(obs["ray_hit_type"], device=device, dtype=torch.long),
        "vitals": torch.as_tensor(obs["vitals"], device=device, dtype=torch.float32),
        "ent_features": torch.as_tensor(obs["ent_features"], device=device, dtype=torch.float32),
        "ent_type": torch.as_tensor(obs["ent_type"], device=device, dtype=torch.long),
        "ent_mask": torch.as_tensor(obs["ent_mask"], device=device, dtype=torch.float32),
    }


class PPOTrainer:
    def __init__(
        self,
        model: RayMemNet,
        cfg: PPOConfig,
        device: torch.device,
        use_rnd: bool = True,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.rnd = RNDModule(model.fused_dim).to(device) if use_rnd else None
        params = list(self.model.parameters())
        if self.rnd is not None:
            params += list(self.rnd.predictor.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, eps=1e-5, weight_decay=1e-4)

    def update(self, buf: RecurrentRolloutBuffer, ent_coef: float) -> dict[str, float]:
        T, N = buf.T, buf.N
        seq_len = self.cfg.seq_len
        assert T % seq_len == 0, f"rollout_steps {T} must be divisible by seq_len {seq_len}"
        n_chunks_per_env = T // seq_len
        total_chunks = n_chunks_per_env * N

        # Reshape (T, N, ...) -> (N * n_chunks, seq_len, ...)
        def to_chunks(arr: np.ndarray) -> np.ndarray:
            # arr: (T, N, ...) -> (n_chunks, seq_len, N, ...) -> (N, n_chunks, seq_len, ...) -> (total_chunks, seq_len, ...)
            rest = arr.shape[2:]
            x = arr.reshape(n_chunks_per_env, seq_len, N, *rest)
            x = np.moveaxis(x, 2, 0)  # (N, n_chunks, seq_len, ...)
            return x.reshape(total_chunks, seq_len, *rest)

        c_ray_dist = to_chunks(buf.ray_distance)
        c_ray_hit = to_chunks(buf.ray_hit_type)
        c_vitals = to_chunks(buf.vitals)
        c_ent_feat = to_chunks(buf.ent_features)
        c_ent_type = to_chunks(buf.ent_type)
        c_ent_mask = to_chunks(buf.ent_mask)
        c_prev_act = to_chunks(buf.prev_actions)
        c_act = to_chunks(buf.actions)
        c_old_logp = to_chunks(buf.logprobs)
        c_old_val = to_chunks(buf.values)
        c_adv = to_chunks(buf.advantages)
        c_ret = to_chunks(buf.returns)
        c_done_before = to_chunks(buf.done_before)
        c_aux = to_chunks(buf.aux_targets)
        c_h0 = to_chunks(buf.h_init)[:, 0, :]  # (total_chunks, H)
        c_grid = to_chunks(buf.grids) if buf.grids is not None else None

        # Normalize advantages over the entire rollout
        adv_mean = c_adv.mean()
        adv_std = c_adv.std() + 1e-8
        c_adv = (c_adv - adv_mean) / adv_std

        mb_size = max(1, total_chunks // self.cfg.num_minibatches)
        stats = {"pg_loss": 0.0, "vf_loss": 0.0, "entropy": 0.0, "aux_loss": 0.0, "rnd_loss": 0.0, "kl": 0.0}
        n_updates = 0

        for _ in range(self.cfg.ppo_epochs):
            perm = np.random.permutation(total_chunks)
            kl_break = False
            for start in range(0, total_chunks, mb_size):
                idx = perm[start : start + mb_size]
                obs_mb = {
                    "ray_distance": torch.as_tensor(c_ray_dist[idx], device=self.device, dtype=torch.float32),
                    "ray_hit_type": torch.as_tensor(c_ray_hit[idx], device=self.device, dtype=torch.long),
                    "vitals": torch.as_tensor(c_vitals[idx], device=self.device, dtype=torch.float32),
                    "ent_features": torch.as_tensor(c_ent_feat[idx], device=self.device, dtype=torch.float32),
                    "ent_type": torch.as_tensor(c_ent_type[idx], device=self.device, dtype=torch.long),
                    "ent_mask": torch.as_tensor(c_ent_mask[idx], device=self.device, dtype=torch.float32),
                }
                prev_act_mb = torch.as_tensor(c_prev_act[idx], device=self.device, dtype=torch.float32)
                act_mb = torch.as_tensor(c_act[idx], device=self.device, dtype=torch.float32)
                old_logp_mb = torch.as_tensor(c_old_logp[idx], device=self.device, dtype=torch.float32)
                old_val_mb = torch.as_tensor(c_old_val[idx], device=self.device, dtype=torch.float32)
                adv_mb = torch.as_tensor(c_adv[idx], device=self.device, dtype=torch.float32)
                ret_mb = torch.as_tensor(c_ret[idx], device=self.device, dtype=torch.float32)
                done_mb = torch.as_tensor(c_done_before[idx], device=self.device, dtype=torch.float32)
                aux_mb = torch.as_tensor(c_aux[idx], device=self.device, dtype=torch.float32)
                h0_mb = torch.as_tensor(c_h0[idx], device=self.device, dtype=torch.float32).unsqueeze(0)
                grid_mb = (
                    torch.as_tensor(c_grid[idx], device=self.device, dtype=torch.float32)
                    if c_grid is not None
                    else None
                )

                logits, values, aux_logits, fused = self.model.forward_sequence(
                    obs_mb, prev_act_mb, h0_mb, done_mb, grid_mb
                )
                dist = self.model.make_dist(logits)
                if self.model.cfg.factored_policy:
                    new_logp = dist.log_prob(act_mb)
                    entropy = dist.entropy().mean()
                else:
                    new_logp = dist.log_prob(act_mb).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                logratio = new_logp - old_logp_mb
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()

                pg_loss1 = -adv_mb * ratio
                pg_loss2 = -adv_mb * torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss
                v_clipped = old_val_mb + torch.clamp(values - old_val_mb, -self.cfg.clip_coef, self.cfg.clip_coef)
                vf_loss = 0.5 * torch.max((values - ret_mb) ** 2, (v_clipped - ret_mb) ** 2).mean()

                aux_loss = F.binary_cross_entropy_with_logits(aux_logits, aux_mb)

                loss = pg_loss + self.cfg.vf_coef * vf_loss - ent_coef * entropy + self.cfg.aux_coef * aux_loss
                rnd_loss_val = 0.0
                if self.rnd is not None:
                    rnd_loss = self.rnd.predictor_loss(fused.reshape(-1, fused.shape[-1]))
                    loss = loss + self.cfg.rnd_loss_coef * rnd_loss
                    rnd_loss_val = float(rnd_loss.item())

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                if self.rnd is not None:
                    nn.utils.clip_grad_norm_(self.rnd.predictor.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                stats["pg_loss"] += float(pg_loss.item())
                stats["vf_loss"] += float(vf_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["aux_loss"] += float(aux_loss.item())
                stats["rnd_loss"] += rnd_loss_val
                stats["kl"] += float(approx_kl.item())
                n_updates += 1

                if approx_kl.item() > 1.5 * self.cfg.target_kl:
                    kl_break = True
                    break
            if kl_break:
                break

        if n_updates > 0:
            for k in stats:
                stats[k] /= n_updates
        return stats
