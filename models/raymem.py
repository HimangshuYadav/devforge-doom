"""RayMem-Net: Compact, CPU-fast spatial-memory actor-critic for ViZDoom."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact DoomEnv observation constants (kept in sync with doom_env.spaces)
NUM_RAYS = 64
NUM_RAY_TYPES = 6  # none, wall, door, locked_door, enemy, item
RAY_RANGE = 1024.0
VITALS_DIM = 17
NUM_ENTITY_TYPES = 12
ENTITY_FEAT_DIM = 5
ACTION_DIM = 9
ACTION_LOGIT_DIM = 12  # 3 (move) + 3 (strafe) + 3 (turn) + 3 (attack, use, next_weapon)
FRAME_SKIP = 4

# Calibrated ViZDoom steady-state turn angle per 4-tic step when TURN_LEFT / TURN_RIGHT is held
# (measured via doom_env.privileged_state()["angle"]: 14.0625 deg/step).
DEFAULT_TURN_STEP_RAD = math.radians(14.0625)


class FactoredActionDist:
    """Factored distribution over DOOM's MultiBinary(9) buttons without self-cancelling moves.

    Logits layout (12):
      [0:3]  -> move:   0=none, 1=MOVE_FORWARD, 2=MOVE_BACKWARD
      [3:6]  -> strafe: 0=none, 1=MOVE_LEFT,    2=MOVE_RIGHT
      [6:9]  -> turn:   0=none, 1=TURN_LEFT,    2=TURN_RIGHT
      [9:12] -> binary: ATTACK, USE, SELECT_NEXT_WEAPON
    """

    def __init__(self, logits: torch.Tensor, temperature: float = 1.0):
        scaled = logits / temperature
        self.move = torch.distributions.Categorical(logits=scaled[..., 0:3])
        self.strafe = torch.distributions.Categorical(logits=scaled[..., 3:6])
        self.turn = torch.distributions.Categorical(logits=scaled[..., 6:9])
        self.binary = torch.distributions.Bernoulli(logits=scaled[..., 9:12])

    def _indices_to_multibinary(
        self,
        m: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros(*m.shape, ACTION_DIM, device=m.device, dtype=torch.float32)
        out[..., 0] = (m == 1).float()
        out[..., 1] = (m == 2).float()
        out[..., 2] = (s == 1).float()
        out[..., 3] = (s == 2).float()
        out[..., 4] = (t == 1).float()
        out[..., 5] = (t == 2).float()
        out[..., 6:9] = b
        return out

    @staticmethod
    def multibinary_to_indices(actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        def pair_to_idx(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
            idx = torch.zeros_like(pos, dtype=torch.long)
            idx = torch.where((pos > 0.5) & (neg <= 0.5), torch.ones_like(idx), idx)
            idx = torch.where((neg > 0.5) & (pos <= 0.5), torch.full_like(idx, 2), idx)
            return idx

        m = pair_to_idx(actions[..., 0], actions[..., 1])
        s = pair_to_idx(actions[..., 2], actions[..., 3])
        t = pair_to_idx(actions[..., 4], actions[..., 5])
        b = actions[..., 6:9].float()
        return m, s, t, b

    def sample(self) -> torch.Tensor:
        return self._indices_to_multibinary(
            self.move.sample(),
            self.strafe.sample(),
            self.turn.sample(),
            self.binary.sample(),
        )

    def mode(self) -> torch.Tensor:
        return self._indices_to_multibinary(
            self.move.logits.argmax(dim=-1),
            self.strafe.logits.argmax(dim=-1),
            self.turn.logits.argmax(dim=-1),
            (self.binary.probs >= 0.5).float(),
        )

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        m, s, t, b = self.multibinary_to_indices(actions)
        return (
            self.move.log_prob(m)
            + self.strafe.log_prob(s)
            + self.turn.log_prob(t)
            + self.binary.log_prob(b).sum(dim=-1)
        )

    def entropy(self) -> torch.Tensor:
        return (
            self.move.entropy()
            + self.strafe.entropy()
            + self.turn.entropy()
            + self.binary.entropy().sum(dim=-1)
        )


@dataclass
class RayMemConfig:
    ray_embed_dim: int = 128
    vitals_embed_dim: int = 64
    entity_embed_dim: int = 64
    grid_embed_dim: int = 64
    gru_hidden_dim: int = 256
    use_grid: bool = True
    grid_size: int = 32
    grid_cell_size: float = 80.0  # 32 * 80 = 2560 units (+/- 1280 around player)
    grid_channels: int = 6  # free/visited, wall, door, locked_door, item/key, enemy
    turn_step_rad: float = DEFAULT_TURN_STEP_RAD
    use_depth: bool = False
    factored_policy: bool = True


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class RayEncoder(nn.Module):
    """Circular 1D CNN over 64 360-degree rays (distance + proximity + one-hot hit type)."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        in_ch = 2 + NUM_RAY_TYPES
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 8, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.apply(_ortho_init)

    def forward(self, distance: torch.Tensor, hit_type: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(hit_type.clamp(0, NUM_RAY_TYPES - 1), NUM_RAY_TYPES).float()
        prox = (1.0 - distance).clamp(0.0, 1.0).unsqueeze(-1)
        x = torch.cat([distance.unsqueeze(-1), prox, onehot], dim=-1)
        x = x.transpose(1, 2).contiguous()
        feat = self.conv(x).flatten(1)
        return self.proj(feat)


class VitalsEncoder(nn.Module):
    """MLP over normalized vitals + previous action (for edge-triggered USE/weapon awareness)."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        scales = torch.tensor(
            [
                100.0, 100.0, 7.0, 50.0,
                200.0, 50.0, 50.0, 300.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                20.0, 20.0, 20.0,
            ],
            dtype=torch.float32,
        )
        self.register_buffer("vitals_scale", scales)
        self.net = nn.Sequential(
            nn.Linear(VITALS_DIM + ACTION_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.apply(_ortho_init)

    def forward(self, vitals: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        v = vitals / self.vitals_scale
        return self.net(torch.cat([v, prev_action], dim=-1))


class EntityEncoder(nn.Module):
    """Shared per-entity MLP + 2-query masked attention pooling over visible entities."""

    def __init__(self, out_dim: int = 64, embed_dim: int = 16, num_heads: int = 2):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_ENTITY_TYPES, embed_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM + embed_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.num_heads = num_heads
        self.attn_logits = nn.Linear(64, num_heads)
        self.proj = nn.Sequential(
            nn.Linear(64 * num_heads, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.apply(_ortho_init)
        nn.init.normal_(self.type_emb.weight, std=0.1)
        with torch.no_grad():
            self.type_emb.weight[0].zero_()

    def forward(
        self,
        features: torch.Tensor,
        entity_type: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        f = features.clone()
        f[..., 3:5] = f[..., 3:5] / 20.0
        emb = self.type_emb(entity_type.clamp(0, NUM_ENTITY_TYPES - 1))
        h = self.mlp(torch.cat([f, emb], dim=-1))

        valid = mask > 0.5
        has_any = valid.any(dim=-1, keepdim=True)
        scores = self.attn_logits(h).transpose(1, 2)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e4)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights, h).reshape(h.shape[0], -1)
        return self.proj(pooled * has_any.float())


class SpatialGridMemory(nn.Module):
    """Egocentric 32x32x6 occupancy/landmark grid updated from rays, visible entities, and ego motion."""

    CH_FREE = 0
    CH_WALL = 1
    CH_DOOR = 2
    CH_LOCKED = 3
    CH_ITEM = 4
    CH_ENEMY = 5

    def __init__(
        self,
        grid_size: int = 32,
        cell_size: float = 80.0,
        out_dim: int = 64,
        turn_step_rad: float = DEFAULT_TURN_STEP_RAD,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.turn_step_rad = turn_step_rad
        self.half_extent = (grid_size * cell_size) * 0.5

        idx = torch.arange(grid_size, dtype=torch.float32)
        fwd_1d = (grid_size * 0.5 - 0.5 - idx) * cell_size
        left_1d = (grid_size * 0.5 - 0.5 - idx) * cell_size
        fwd_grid, left_grid = torch.meshgrid(fwd_1d, left_1d, indexing="ij")
        self.register_buffer("cell_fwd", fwd_grid.contiguous().clone(), persistent=False)
        self.register_buffer("cell_left", left_grid.contiguous().clone(), persistent=False)

        ray_angles = torch.arange(NUM_RAYS, dtype=torch.float32) * (2.0 * math.pi / NUM_RAYS)
        self.register_buffer("ray_cos", torch.cos(ray_angles), persistent=False)
        self.register_buffer("ray_sin", torch.sin(ray_angles), persistent=False)
        self.register_buffer("free_fracs", torch.linspace(0.05, 0.92, 12), persistent=False)

        self.cnn = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        ds = grid_size // 8
        self.proj = nn.Sequential(
            nn.Linear(32 * ds * ds, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.apply(_ortho_init)

    def init_grid(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, 6, self.grid_size, self.grid_size, device=device, dtype=torch.float32)

    @torch.no_grad()
    def update_grid(
        self,
        prev_grid: torch.Tensor,
        vitals: torch.Tensor,
        prev_action: torch.Tensor,
        ray_distance: torch.Tensor,
        ray_hit_type: torch.Tensor,
        ent_features: torch.Tensor | None = None,
        ent_type: torch.Tensor | None = None,
        ent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = prev_grid.shape[0]
        H = W = self.grid_size
        device = prev_grid.device

        df = vitals[:, 14] * FRAME_SKIP
        dl = -vitals[:, 15] * FRAME_SKIP
        turn_dir = prev_action[:, 4] - prev_action[:, 5]
        dtheta = turn_dir * self.turn_step_rad

        cos_t = torch.cos(dtheta)[:, None, None]
        sin_t = torch.sin(dtheta)[:, None, None]
        f_new = self.cell_fwd.unsqueeze(0)
        l_new = self.cell_left.unsqueeze(0)

        f_old = df[:, None, None] + f_new * cos_t - l_new * sin_t
        l_old = dl[:, None, None] + f_new * sin_t + l_new * cos_t

        sample_grid = torch.stack([-l_old / self.half_extent, -f_old / self.half_extent], dim=-1)
        warped = F.grid_sample(prev_grid, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        # High persistence on static structure/landmarks so locked doors stay remembered across backtracking
        warped[:, self.CH_FREE] *= 0.998
        warped[:, self.CH_WALL] *= 0.999
        warped[:, self.CH_DOOR] *= 0.995
        warped[:, self.CH_LOCKED] *= 0.9995
        warped[:, self.CH_ITEM] *= 0.995
        warped[:, self.CH_ENEMY] *= 0.65

        center = H // 2
        warped[:, self.CH_FREE, center - 1 : center + 1, center - 1 : center + 1] = 1.0
        warped[:, self.CH_ITEM, center - 1 : center + 1, center - 1 : center + 1] = 0.0

        dist_units = ray_distance * RAY_RANGE
        r_steps = dist_units.unsqueeze(-1) * self.free_fracs.view(1, 1, -1)
        rf = r_steps * self.ray_cos.view(1, NUM_RAYS, 1)
        rl = r_steps * self.ray_sin.view(1, NUM_RAYS, 1)
        rc_free = torch.floor(H * 0.5 - rl / self.cell_size).long().clamp(0, W - 1)
        rr_free = torch.floor(H * 0.5 - rf / self.cell_size).long().clamp(0, H - 1)
        warped_flat = warped.view(B, 6, H * W)
        free_lin = (rr_free * W + rc_free).view(B, -1)
        warped_flat[:, self.CH_FREE].scatter_(1, free_lin, 1.0)
        warped_flat[:, self.CH_DOOR].scatter_(1, free_lin, 0.0)
        warped_flat[:, self.CH_LOCKED].scatter_(1, free_lin, 0.0)
        warped_flat[:, self.CH_ITEM].scatter_(1, free_lin, 0.0)

        hit_f = dist_units * self.ray_cos.unsqueeze(0)
        hit_l = dist_units * self.ray_sin.unsqueeze(0)
        hit_r = torch.floor(H * 0.5 - hit_f / self.cell_size).long()
        hit_c = torch.floor(W * 0.5 - hit_l / self.cell_size).long()
        in_bounds = (hit_r >= 0) & (hit_r < H) & (hit_c >= 0) & (hit_c < W) & (ray_hit_type > 0)
        hit_lin = hit_r.clamp(0, H - 1) * W + hit_c.clamp(0, W - 1)

        for ray_t, ch in ((1, self.CH_WALL), (2, self.CH_DOOR), (3, self.CH_LOCKED), (5, self.CH_ITEM), (4, self.CH_ENEMY)):
            m = in_bounds & (ray_hit_type == ray_t)
            if m.any():
                b_i, k_i = torch.nonzero(m, as_tuple=True)
                warped_flat[b_i, ch, hit_lin[b_i, k_i]] = 1.0

        if ent_features is not None and ent_type is not None and ent_mask is not None:
            valid = ent_mask > 0.5
            edist = ent_features[..., 0] * RAY_RANGE
            ef = edist * ent_features[..., 2]
            el = edist * ent_features[..., 1]
            er = torch.floor(H * 0.5 - ef / self.cell_size).long()
            ec = torch.floor(W * 0.5 - el / self.cell_size).long()
            eb = valid & (er >= 0) & (er < H) & (ec >= 0) & (ec < W)

            is_enemy = eb & (ent_type >= 1) & (ent_type <= 3)
            if is_enemy.any():
                b_i, e_i = torch.nonzero(is_enemy, as_tuple=True)
                warped_flat[b_i, self.CH_ENEMY, er[b_i, e_i] * W + ec[b_i, e_i]] = 1.0

            is_key_or_pickup = eb & (ent_type >= 5) & (ent_type <= 9)
            if is_key_or_pickup.any():
                b_i, e_i = torch.nonzero(is_key_or_pickup, as_tuple=True)
                val = torch.where(ent_type[b_i, e_i] == 9, 1.0, 0.7)
                warped_flat[b_i, self.CH_ITEM, er[b_i, e_i] * W + ec[b_i, e_i]] = val

        return warped.clamp(0.0, 1.0)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return self.proj(self.cnn(grid).flatten(1))


class RayMemNet(nn.Module):
    """Recurrent spatial-memory actor-critic with factored policy & auxiliary landmark prediction."""

    def __init__(self, cfg: RayMemConfig | None = None):
        super().__init__()
        self.cfg = cfg or RayMemConfig()
        c = self.cfg

        self.ray_enc = RayEncoder(c.ray_embed_dim)
        self.vitals_enc = VitalsEncoder(c.vitals_embed_dim)
        self.entity_enc = EntityEncoder(c.entity_embed_dim)

        fused_dim = c.ray_embed_dim + c.vitals_embed_dim + c.entity_embed_dim
        if c.use_grid:
            self.grid_mem = SpatialGridMemory(
                grid_size=c.grid_size,
                cell_size=c.grid_cell_size,
                out_dim=c.grid_embed_dim,
                turn_step_rad=c.turn_step_rad,
            )
            fused_dim += c.grid_embed_dim
        else:
            self.grid_mem = None

        self.fused_dim = fused_dim
        self.gru = nn.GRU(fused_dim, c.gru_hidden_dim, batch_first=True)

        out_logits = ACTION_LOGIT_DIM if c.factored_policy else ACTION_DIM
        self.policy_head = nn.Sequential(
            nn.Linear(c.gru_hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, out_logits),
        )
        self.value_head = nn.Sequential(
            nn.Linear(c.gru_hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(c.gru_hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

        self.policy_head.apply(_ortho_init)
        self.value_head.apply(_ortho_init)
        self.aux_head.apply(_ortho_init)
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def make_dist(self, logits: torch.Tensor, temperature: float = 1.0):
        if self.cfg.factored_policy:
            return FactoredActionDist(logits, temperature=temperature)
        return torch.distributions.Bernoulli(logits=logits / temperature)

    def init_state(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        state = {
            "h": torch.zeros(1, batch_size, self.cfg.gru_hidden_dim, device=device),
            "prev_action": torch.zeros(batch_size, ACTION_DIM, device=device),
        }
        if self.grid_mem is not None:
            state["grid"] = self.grid_mem.init_grid(batch_size, device)
        return state

    def encode_obs(
        self,
        obs: dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r_feat = self.ray_enc(obs["ray_distance"], obs["ray_hit_type"])
        v_feat = self.vitals_enc(obs["vitals"], prev_action)
        e_feat = self.entity_enc(obs["ent_features"], obs["ent_type"], obs["ent_mask"])
        parts = [r_feat, v_feat, e_feat]
        if self.grid_mem is not None:
            assert grid is not None
            parts.append(self.grid_mem(grid))
        return torch.cat(parts, dim=-1)

    def step(
        self,
        obs: dict[str, torch.Tensor],
        state: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        next_grid = None
        if self.grid_mem is not None:
            next_grid = self.grid_mem.update_grid(
                state["grid"],
                obs["vitals"],
                state["prev_action"],
                obs["ray_distance"],
                obs["ray_hit_type"],
                obs["ent_features"],
                obs["ent_type"],
                obs["ent_mask"],
            )
        fused = self.encode_obs(obs, state["prev_action"], next_grid)
        gru_out, next_h = self.gru(fused.unsqueeze(1), state["h"])
        latent = gru_out.squeeze(1)

        logits = self.policy_head(latent)
        value = self.value_head(latent).squeeze(-1)
        aux_logits = self.aux_head(latent)

        next_state = {
            "h": next_h,
            "prev_action": state["prev_action"],
        }
        if next_grid is not None:
            next_state["grid"] = next_grid
        return logits, value, aux_logits, fused, next_state

    def forward_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        prev_action_seq: torch.Tensor,
        init_h: torch.Tensor,
        done_seq: torch.Tensor,
        grid_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = prev_action_seq.shape[:2]
        flat_obs = {k: v.reshape(B * T, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_prev = prev_action_seq.reshape(B * T, ACTION_DIM)
        flat_grid = grid_seq.reshape(B * T, *grid_seq.shape[2:]) if grid_seq is not None else None

        fused = self.encode_obs(flat_obs, flat_prev, flat_grid).view(B, T, -1)

        h = init_h
        if not done_seq.any():
            latents, _ = self.gru(fused, h)
        else:
            outputs = []
            for t in range(T):
                keep = (1.0 - done_seq[:, t]).view(1, B, 1)
                h = h * keep
                out_t, h = self.gru(fused[:, t : t + 1, :], h)
                outputs.append(out_t)
            latents = torch.cat(outputs, dim=1)

        lat_flat = latents.reshape(B * T, -1)
        logits = self.policy_head(lat_flat).view(B, T, -1)
        values = self.value_head(lat_flat).view(B, T)
        aux_logits = self.aux_head(lat_flat).view(B, T, 2)
        return logits, values, aux_logits, fused
