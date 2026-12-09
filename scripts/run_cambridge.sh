#!/bin/bash
# KeyLoc on cambridge: 3DGS map (train.py), landmarks (build_landmarks.py), localization + evaluation (localize.py).
# Usage: bash scripts/run_cambridge.sh [scene ...]     (data in data/cambridge/<scene>, outputs in output/cambridge/<scene>)
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/cambridge}
OUT=${OUT:-output/cambridge}

[ $# -gt 0 ] && SCENES=("$@") || SCENES=(GreatCourt KingsCollege OldHospital ShopFacade StMarysChurch)
for s in "${SCENES[@]}"; do
    echo "=== $s"
    [ -f "$OUT/$s/point_cloud/iteration_30000/point_cloud.ply" ] || \
        python train.py -s "$DATA/$s" -m "$OUT/$s" --iterations 30000 --data_device cpu --images processed -r 1 --densify_grad_threshold 0.0004 --position_lr_init 0.000016 --scaling_lr 0.001
    python build_landmarks.py -m "$OUT/$s" --cfg configs/keyloc_cambridge.yaml --masks "$DATA/$s/processed/masks.pkl"
    python localize.py -m "$OUT/$s" --cfg configs/keyloc_cambridge.yaml
done
python scripts/summarize.py "$OUT" "${SCENES[@]}"
