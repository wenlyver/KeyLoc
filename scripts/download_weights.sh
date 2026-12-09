#!/bin/bash
# SuperPoint weights (Magic Leap, non-commercial research use only: see the license at
# https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE).
set -e
cd "$(dirname "$0")/../encoders"
mkdir -p weights
curl -L -o weights/superpoint_v1.pth \
    https://github.com/magicleap/SuperGluePretrainedNetwork/raw/master/models/weights/superpoint_v1.pth
echo "938af9f432d327751dcbc0d6c7a0448b  weights/superpoint_v1.pth" | md5sum -c -
