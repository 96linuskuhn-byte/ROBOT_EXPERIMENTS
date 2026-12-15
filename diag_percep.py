import math, numpy as np, torch
import push_t as P
from eval_policy import load
from eval_chain import load_percep, perceive

cfg, policy, pre, post = load("outputs/run_chain/checkpoints/008000/pretrained_model", 10)
net = load_percep(); env = P.PushTEnv("arm", seed=2000, vmax=0.35)
rows = []
for ep in range(10):
    obs = env.reset(); policy.reset()
    for k in range(400):
        tp = obs["t_pose"]; pose, th = perceive(net, obs["front"])
        e_pos = math.hypot(pose[0] - tp[0], pose[1] - tp[1]) * 1000
        e_ang = abs(math.degrees(math.atan2(math.sin(th - tp[2]), math.cos(th - tp[2]))))
        tip = obs["tip"]; dtip = math.hypot(tip[0] - tp[0], tip[1] - tp[1]); 
        rows.append((ep, k, tp[0], tp[1], tp[2], e_pos, e_ang, dtip, tip[2]))
        batch = {"observation.state": torch.from_numpy(obs["state"])[None], "observation.environment_state": torch.from_numpy(pose)[None]}
        with torch.no_grad():
            act = post(policy.select_action(pre(batch))).squeeze().cpu().numpy()
        obs, _ = env.step(act[:2], lift=bool(act[2] > (P.TIP_Z + P.LIFT_Z) / 2))
        if obs["metrics"]["success"] and k > 150: pass
np.save("outputs/percep/diag_rows.npy", np.array(rows))
