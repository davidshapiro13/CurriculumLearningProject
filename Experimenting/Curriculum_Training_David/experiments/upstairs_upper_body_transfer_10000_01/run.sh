#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
experiment="Curriculum_Training_David/experiments/upstairs_upper_body_transfer_10000_01"
.venv/bin/python -u -m Curriculum_Training_David train \
  --config "$experiment/config_seed_0.json" \
  --run "$experiment/seed_0" --best-by-distance \
  --initialize-from "Curriculum_Training_David/experiments/designer_comparison_04/level_0/seed_0" 2>&1 | tee "$experiment/seed_0.log"
.venv/bin/python -m Curriculum_Training_David.threshold_experiment report --output "$experiment"
.venv/bin/python -m Curriculum_Training_David video --run "$experiment/seed_0"
