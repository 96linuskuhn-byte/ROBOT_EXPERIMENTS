"""Laedt einen trainierten Checkpoint und laesst ihn im Simulator Aktionen vorhersagen (Rueckrichtung der Pipeline)."""
import sys
import numpy as np
import torch
import push_t as P
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def main(ckpt, n=8):
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = "mps" if torch.backends.mps.is_available() else "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt)
    env = P.PushTEnv("arm", seed=3)
    obs = env.observe(render=True)
    policy.reset()
    for i in range(n):
        batch = {
            "observation.images.front": torch.from_numpy(obs["front"]).permute(2, 0, 1).float().div(255)[None],
            "observation.images.wrist": torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().div(255)[None],
            "observation.state": torch.from_numpy(obs["state"])[None],
            "observation.environment_state": torch.from_numpy(obs["t_pose"])[None],
        }
        with torch.no_grad():
            act = post(policy.select_action(pre(batch)))
        a = act.squeeze().cpu().numpy()
        obs, _ = env.step(a[:2], lift=bool(a[2] > (P.TIP_Z + P.LIFT_Z) / 2))
        print(i, "Aktion", np.round(a, 3), "Spitze", np.round(env.tip_pos(), 3))


if __name__ == "__main__":
    main(sys.argv[1])
