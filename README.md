# Push-T mit dem SO-101 (MuJoCo)

Simulation, Experte, Policy-Training und Auswertung für Push-T mit dem SO-101 aus der
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`robotstudio_so101`). Ziel: ein Ablauf,
der später am echten Roboter stabil läuft.

## Kette

```
Frontbild → Wahrnehmungsnetz → T-Lage (x, y, cos, sin) → Policy (Diffusion) → N Aktionsfolgen
                                                                  ↓
                         Zwilling spielt jede Folge voraus → Wertfunktion bewertet → beste Folge wird ausgeführt
```

Ein Experte (Planer mit Weltmodell und Wertfunktion) erzeugt die Demos und übernimmt aus Fehlzuständen der Policy
(DAgger-artig). Details zum Stand und zu den Messungen stehen nicht hier, sondern in den Lauf-Ordnern (`outputs/runs/`).

## Aufbau

| Pfad | Inhalt |
|---|---|
| `pusht/` | Paket mit den getrennten Schnittstellen: `robot`, `pose`, `proposer`, `twin`, `scoring`, `selection`, `runmeta` |
| `configs/` | JSON-Voreinstellungen für Auswertungen (`--config`) |
| `tests/` | Tests (`python -m unittest discover -s tests`) |
| `push_t.py` | Simulator, Viewer (mjpython), Aufnahme, LeRobot-Export |
| `expert*.py`, `value_iter.py`, `worldmodel_*.py` | Experte, Wertfunktion, Weltmodell |
| `percep_*.py` | Wahrnehmungsnetz (Daten, Training, Beschriftung) |
| `eval_chain_v2.py` | Auswertung der Kette (mit „beste von N") |
| `time_selection.py` | Zeitmessung der Auswahl |
| übrige `*.py` | Experimente und Hilfsskripte |

Die Schnittstellen sind so geschnitten, dass am echten Aufbau nur `Robot`, `PoseEstimator` und `Twin` ausgetauscht werden.

## Benutzung

MuJoCo Menagerie muss unter `~/Developer/mujoco_menagerie` liegen (oder `MENAGERIE_PATH` setzen).

```bash
# Viewer mit Policy (macOS: mjpython)
.venv/bin/mjpython push_t.py --mode arm --no-record --policy <checkpoint>/pretrained_model

# Auswertung: beste von 16, Zwilling im selben Simulator
.venv/bin/python eval_chain_v2.py <checkpoint>/pretrained_model --config configs/eval_best_of_16_oracle.json

# Zeit pro Auswahl
.venv/bin/python time_selection.py <checkpoint>/pretrained_model

# Tests (schnell) und Regressionstest (langsam, braucht Checkpoint)
.venv/bin/python -m unittest discover -s tests
RUN_SLOW=1 .venv/bin/python -m unittest tests.test_regression
```

Jeder Lauf von `eval_chain_v2.py` legt `outputs/runs/<zeit>_<label>/meta.json` (Einstellungen, Git-Stand, Versionen)
und `result.json` an.

## Nicht im Repository

`outputs/`, `datasets/`, Modellgewichte (`*.pt`), Wertfunktion (`*.npy`) und Videos sind zu groß bzw. wieder erzeugbar und
stehen in `.gitignore`. Die Wertfunktion entsteht mit `value_iter.py` aus dem Weltmodell (`worldmodel_*.py`).
