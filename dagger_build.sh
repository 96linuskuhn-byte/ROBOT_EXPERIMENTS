#!/bin/bash
# Baut aus den drei Uebernahme-Datensaetzen einen bildfreien Datensatz mit geschaetzter Lage und fuehrt ihn mit der Basis zusammen.
set -e
cd /Users/linuskuhn/Developer/ROBOT_EXPERIMENTS
PY=.venv/bin/python; ED=.venv/bin/lerobot-edit-dataset
rm -rf outputs/dagger/state_* outputs/dagger/merged outputs/dagger/merged_stats
for i in 0 1 2; do
  $ED --repo_id local/expert_arm_v5_dagger --root datasets/expert_arm_v5_dagger_$i --new_repo_id local/dagger_state_$i --new_root outputs/dagger/state_$i \
      --operation.type remove_feature --operation.feature_names '["observation.images.front","observation.images.wrist"]' 2>&1 | grep -a -i "error\|Traceback" || true
  $PY make_state_dataset.py outputs/dagger/state_$i
  $PY percep_label_generic.py datasets/expert_arm_v5_dagger_$i local/expert_arm_v5_dagger outputs/dagger/state_$i 2>&1 | grep -a "alle \|Rand:\|gespeichert\|Traceback\|Error"
done
$ED --new_repo_id local/expert_arm_v5_plus_dagger --new_root outputs/dagger/merged --operation.type merge \
    --operation.repo_ids '["local/expert_arm_v5_state","local/dagger_state_0","local/dagger_state_1","local/dagger_state_2"]' \
    --operation.roots '["outputs/ds_v5_state","outputs/dagger/state_0","outputs/dagger/state_1","outputs/dagger/state_2"]' 2>&1 | grep -a -i "error\|Traceback" || true
$ED --repo_id local/expert_arm_v5_plus_dagger --root outputs/dagger/merged --new_repo_id local/expert_arm_v5_plus_dagger --new_root outputs/dagger/merged_stats \
    --operation.type recompute_stats 2>&1 | grep -a -i "error\|Traceback" || true
$PY - <<'PY'
import json
i = json.load(open("outputs/dagger/merged_stats/meta/info.json"))
print("MERGED: Episoden", i["total_episodes"], "Frames", i["total_frames"], list(i["features"]))
PY
