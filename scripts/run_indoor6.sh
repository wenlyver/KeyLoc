#!/bin/bash
# KeyLoc on indoor6: 3DGS map (train.py), landmarks (build_landmarks.py), localization + evaluation (localize.py).
# Usage: bash scripts/run_indoor6.sh [scene ...]     (data in data/indoor6/<scene>, outputs in output/indoor6/<scene>)
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/indoor6}
OUT=${OUT:-output/indoor6}

[ $# -gt 0 ] && SCENES=("$@") || SCENES=(scene1 scene2a scene3 scene4a scene5 scene6)
for s in "${SCENES[@]}"; do
    echo "=== $s"
    [ -f "$OUT/$s/point_cloud/iteration_30000/point_cloud.ply" ] || \
        python train.py -s "$DATA/$s" -m "$OUT/$s" --iterations 30000 --data_device cpu --images images
    python build_landmarks.py -m "$OUT/$s" --cfg configs/keyloc_indoor6.yaml 
    python localize.py -m "$OUT/$s" --cfg configs/keyloc_indoor6.yaml
done
python scripts/summarize.py "$OUT" "${SCENES[@]}"
