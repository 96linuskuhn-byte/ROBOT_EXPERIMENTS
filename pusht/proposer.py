"""Vorschlaege: die Diffusion Policy zieht N Aktionsfolgen auf einmal (verschiedenes Rauschen)."""
import numpy as np
import torch


class PolicyProposer:
    KEYS = ("observation.state", "observation.environment_state")

    def __init__(self, ckpt, ddim_steps=10):
        from eval_policy import load
        self.cfg, self.policy, self.pre, self.post = load(ckpt, ddim_steps)
        self.n_steps = self.cfg.n_action_steps          # Laenge einer Folge (Checkpoints v5: 32 Schritte = 1,6 s)

    def reset(self):
        self.policy.reset()

    @torch.no_grad()
    def observe(self, state, pose):
        """Beobachtungshistorie fortschreiben (jeden Schritt aufrufen)."""
        from lerobot.policies.utils import populate_queues
        batch = self.pre({"observation.state": torch.from_numpy(state)[None], "observation.environment_state": torch.from_numpy(pose)[None]})
        self.policy._queues = populate_queues(self.policy._queues, batch)

    @torch.no_grad()
    def sample(self, n) -> np.ndarray:
        """-> (n, n_action_steps, 3): Ziel x, y der Spitze und Hebe-Wert je Schritt."""
        q = self.policy._queues
        stack = {k: torch.stack(list(q[k]), dim=1).expand(n, -1, -1).contiguous() for k in self.KEYS}
        acts = self.post(self.policy.diffusion.generate_actions(stack))
        if acts.device.type == "mps":
            torch.mps.synchronize()
        return acts.cpu().numpy()
