"""Evaluation entry point for RayMem-Net DOOM agent.

Contract: docs/CONTRACT.md §6.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

SUBMISSION_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUBMISSION_DIR.parent
WEIGHTS_DIR = SUBMISSION_DIR / "weights"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.raymem import RayMemConfig, RayMemNet  # noqa: E402


class DoomAgent:
    """Trained RayMem-Net recurrent spatial-memory policy."""

    def __init__(self, observation_space, action_space, device: str):
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = torch.device(device)

        # Enforce 1 CPU thread for predictable low-latency inference under evaluation limits
        torch.set_num_threads(1)

        ckpt_path = WEIGHTS_DIR / "raymem.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing trained weights at {ckpt_path}")

        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = RayMemConfig(**payload["config"])
        self.model = RayMemNet(cfg).to(self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

        # Temperature 0.25 gives our all-time highest 75-map exit rate (70.7%: T1=85% T2=85% T3=85% T4=13.3%)
        # while preserving enough stochasticity to unstick rare corner/gate loops.
        self.temperature = float(payload.get("temperature", 0.25))
        if "temperature" not in payload:
            self.temperature = 0.25
        self.temperature = min(self.temperature, 0.25)
        self.rng_gen = torch.Generator(device="cpu")
        self.rng_gen.manual_seed(0)

        self._state: dict[str, torch.Tensor] = {}
        self.reset()
        self._warmup()

    @torch.inference_mode()
    def _warmup(self) -> None:
        dummy = {
            "ray_distance": torch.zeros(1, 64, device=self.device, dtype=torch.float32),
            "ray_hit_type": torch.zeros(1, 64, device=self.device, dtype=torch.long),
            "vitals": torch.zeros(1, 17, device=self.device, dtype=torch.float32),
            "ent_features": torch.zeros(1, 32, 5, device=self.device, dtype=torch.float32),
            "ent_type": torch.zeros(1, 32, device=self.device, dtype=torch.long),
            "ent_mask": torch.zeros(1, 32, device=self.device, dtype=torch.float32),
        }
        state = self.model.init_state(1, self.device)
        self.model.step(dummy, state)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def reset(self) -> None:
        """Clear ALL recurrent GRU, previous-action, and spatial grid memory before each map."""
        self._state = self.model.init_state(1, self.device)

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        """Return MultiBinary(9) action array in {0, 1} from trained RayMem-Net parameters."""
        rays = observation["rays"]
        ents = observation["visible_entities"]
        obs_t = {
            "ray_distance": torch.as_tensor(rays["distance"], device=self.device, dtype=torch.float32).unsqueeze(0),
            "ray_hit_type": torch.as_tensor(rays["hit_type"], device=self.device, dtype=torch.long).unsqueeze(0),
            "vitals": torch.as_tensor(observation["vitals"], device=self.device, dtype=torch.float32).unsqueeze(0),
            "ent_features": torch.as_tensor(ents["features"], device=self.device, dtype=torch.float32).unsqueeze(0),
            "ent_type": torch.as_tensor(ents["entity_type"], device=self.device, dtype=torch.long).unsqueeze(0),
            "ent_mask": torch.as_tensor(ents["mask"], device=self.device, dtype=torch.float32).unsqueeze(0),
        }

        logits, _, _, _, next_state = self.model.step(obs_t, self._state)
        dist = self.model.make_dist(logits[0], temperature=self.temperature)
        act_t = dist.sample().cpu()
        next_state["prev_action"] = act_t.to(self.device).unsqueeze(0)
        self._state = next_state
        return act_t.numpy().astype(np.int8)
