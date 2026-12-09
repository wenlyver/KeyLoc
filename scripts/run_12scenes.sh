#!/bin/bash
# KeyLoc on 12scenes: 3DGS map (train.py), landmarks (build_landmarks.py), localization + evaluation (localize.py).
# Usage: bash scripts/run_12scenes.sh [scene ...]     (data in data/12scenes/<scene>, outputs in output/12scenes/<scene>)
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/12scenes}
OUT=${OUT:-output/12scenes}

[ $# -gt 0 ] && SCENES=("$@") || SCENES=(apt1_kitchen apt1_living apt2_bed apt2_kitchen apt2_living apt2_luke office1_gates362 office1_gates381 office1_lounge office1_manolis office2_5a office2_5b)
for s in "${SCENES[@]}"; do
    echo "=== $s"
    [ -f "$OUT/$s/point_cloud/iteration_30000/point_cloud.ply" ] || \
        python train.py -s "$DATA/$s" -m "$OUT/$s" --iterations 30000 --data_device cpu --images images
    python build_landmarks.py -m "$OUT/$s" --cfg configs/keyloc_12scenes.yaml 
    python localize.py -m "$OUT/$s" --cfg configs/keyloc_12scenes.yaml
done
python scripts/summarize.py "$OUT" "${SCENES[@]}"
