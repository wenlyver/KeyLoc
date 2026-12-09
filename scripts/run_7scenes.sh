#!/bin/bash
# KeyLoc on 7scenes: 3DGS map (train.py), landmarks (build_landmarks.py), localization + evaluation (localize.py).
# Usage: bash scripts/run_7scenes.sh [scene ...]     (data in data/7scenes/<scene>, outputs in output/7scenes/<scene>)
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/7scenes}
OUT=${OUT:-output/7scenes}

[ $# -gt 0 ] && SCENES=("$@") || SCENES=(chess fire heads office pumpkin redkitchen stairs)
for s in "${SCENES[@]}"; do
    echo "=== $s"
    [ -f "$OUT/$s/point_cloud/iteration_30000/point_cloud.ply" ] || \
        python train.py -s "$DATA/$s" -m "$OUT/$s" --iterations 30000 --data_device cpu --images images
    python build_landmarks.py -m "$OUT/$s" --cfg configs/keyloc_7scenes.yaml 
    python localize.py -m "$OUT/$s" --cfg configs/keyloc_7scenes.yaml
done
python scripts/summarize.py "$OUT" "${SCENES[@]}"
