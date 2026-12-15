"""Regressionstest: gleiche Einstellungen -> gleiche Ergebnisse wie bei der Messung (nur mit RUN_SLOW=1 und vorhandenem Checkpoint).
Referenz: beste von 16, Zwilling snapshot, Lage vom Netz, Seed 6000, Episoden 0-2 (Schritte 102, 68, 400; Episode 2 Fehlschlag)."""
import os, subprocess, sys, re, unittest
from pathlib import Path

CKPT = "outputs/run_chain_v5_dagger/checkpoints/040000/pretrained_model"
REF = [(True, 102), (True, 68), (False, 400)]


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1" and Path(CKPT).exists(), "langsam: RUN_SLOW=1 und Checkpoint noetig")
class RegressionTest(unittest.TestCase):
    def test_best_of_16_wie_gemessen(self):
        out = subprocess.run([sys.executable, "eval_chain_v2.py", CKPT, "--n", "16", "--twin", "snapshot", "--pose", "net",
                              "--episodes", "3", "--seed", "6000", "--label", "regression"], capture_output=True, text=True).stdout
        got = [(m[0] == "True", int(m[1])) for m in re.findall(r"success=(\w+).*schritte=(\d+)", out)]
        self.assertEqual(got, REF)


if __name__ == "__main__":
    unittest.main()
