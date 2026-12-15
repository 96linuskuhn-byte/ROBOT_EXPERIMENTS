"""Erzeugt einen kleinen synthetischen Datensatz (Kreisbahn) NUR zum Testen der Trainings-Pipeline."""
import math
import numpy as np
import push_t as P


def main():
    env = P.PushTEnv("arm", seed=0)
    rec = P.Recorder(env, P.HERE / "outputs" / "smoke_data", "local/push_t_arm", "tip_xy")
    sess = P.Session(env, rec, max_steps=120)
    for _ in range(3):
        sess.command("toggle")
        for k in range(120):
            sess.tick([], target=np.array([0.21 + 0.04 * math.sin(k / 15), 0.06 * math.cos(k / 20)]))
            if not sess.recording:
                break
        if sess.recording:
            sess.command("toggle")
    rec.close()


if __name__ == "__main__":
    main()
