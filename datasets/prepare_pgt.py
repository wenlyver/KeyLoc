#!/usr/bin/env python
"""7-Scenes / 12-Scenes with the SfM pseudo ground truth of Brachmann et al. (ICCV 2021).

For every scene, the released SfM model (sfm_gt, SIMPLE_RADIAL camera) and the original images are undistorted by
COLMAP (pycolmap.undistort_images, default options) into the layout read by this repository:
  <out>/<scene>/images/...              undistorted images (same relative names as in sfm_gt)
  <out>/<scene>/sparse/0/{cameras,images,points3D}.bin   PINHOLE model
  <out>/<scene>/list_test.txt           test images (copy of sfm_gt/list_test.txt)

  python datasets/prepare_pgt.py --dataset 7scenes --raw datasets/7scenes --models datasets/7scenes/7scenes_reference_models --out data/7scenes
  python datasets/prepare_pgt.py --dataset 12scenes --raw datasets/12scenes --models datasets/12scenes/12scenes_reference_models --out data/12scenes
--raw is the folder with the original scenes (7-Scenes: <raw>/chess/seq-01/frame-000000.color.png ...; 12-Scenes:
<raw>/apt1/kitchen/data/frame-000000.color.jpg ...); --models the unzipped reference models.
"""
import argparse
import shutil
from pathlib import Path

import pycolmap

SCENES = {
    "7scenes": ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"],
    "12scenes": ["apt1/kitchen", "apt1/living", "apt2/bed", "apt2/kitchen", "apt2/living", "apt2/luke",
                 "office1/gates362", "office1/gates381", "office1/lounge", "office1/manolis", "office2/5a",
                 "office2/5b"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(SCENES))
    ap.add_argument("--raw", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=-1)
    args = ap.parse_args()
    for scene in args.scenes or SCENES[args.dataset]:
        sfm = Path(args.models) / scene / "sfm_gt"
        raw = Path(args.raw) / scene
        out = Path(args.out) / scene.replace("/", "_")
        if (out / "sparse" / "0" / "images.bin").exists():
            print(f"skip {scene}: {out} exists")
            continue
        rec = pycolmap.Reconstruction(str(sfm))
        missing = [im.name for im in rec.images.values() if not (raw / im.name).exists()]
        if missing:
            raise SystemExit(f"{scene}: {len(missing)} images of sfm_gt missing in {raw}, e.g. {missing[:3]}")
        out.mkdir(parents=True, exist_ok=True)
        pycolmap.undistort_images(str(out), str(sfm), str(raw), num_threads=args.threads)
        (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
        for f in ("cameras.bin", "images.bin", "points3D.bin"):
            shutil.move(str(out / "sparse" / f), str(out / "sparse" / "0" / f))
        shutil.copy(sfm / "list_test.txt", out / "list_test.txt")
        und = pycolmap.Reconstruction(str(out / "sparse" / "0"))
        n_test = sum(1 for line in open(out / "list_test.txt") if line.strip())
        print(f"{scene}: {len(und.images)} images ({n_test} test), {len(und.points3D)} points")


if __name__ == "__main__":
    main()
