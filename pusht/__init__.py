"""Push-T mit dem SO-101: Kette Bild -> Lage -> Policy -> "beste von N" mit getrennten Schnittstellen.

Bausteine (jeder hat eine Aufgabe, der Kern kennt nur die Schnittstellen):

    robot.Robot            Zustand lesen, Aktion senden        SimRobot          (echt: So101Robot)
    pose.PoseEstimator     Beobachtung -> T-Lage               NetPose / TruePose / NoisyPose   (echt: Netz oder ArUco)
    proposer.PolicyProposer   zieht N Aktionsfolgen
    twin.Twin              spielt Folgen voraus -> T-Lage      SnapshotTwin / SyncedTwin        (echt: digitaler Zwilling)
    scoring.ValueScorer    bewertet T-Lagen (kleiner = besser)
    selection.BestOfN      verbindet Vorschlaege, Zwilling, Bewertung

Aktionen sind (x, y, lift) je Schritt: Ziel der Stabspitze und "Stab oben".
Das Paket nutzt noch die Skripte im Projektordner (push_t, expert_v4, eval_policy, eval_chain); sie sollen spaeter ins Paket wandern.
"""
__version__ = "0.1.0"
