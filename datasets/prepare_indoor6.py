#!/usr/bin/env python
"""Indoor6 (Do et al., CVPR 2022) in the layout read by this repository.

Inputs, from the Indoor6 release (https://github.com/microsoft/SceneLandmarkLocalization):
  <raw>/<scene>/images/image-XXXXXX.{color.jpg,intrinsics.txt}, <raw>/<scene>/<scene>_{train,val,test}.txt
  <raw>/indoor6-colmap/<scene>/sparse/0    COLMAP model of all images (its image names are the last token of each
                                           intrinsics.txt)
Output, per scene:
  <out>/<scene>/images/image-XXXXXX.color.jpg      undistorted train and test images (validation images dropped)
  <out>/<scene>/sparse/0/{cameras,images,points3D}.bin   PINHOLE model of the train and test images
  <out>/<scene>/sparse/0/points3D.ply              initial points triangulated by the training images only
  <out>/<scene>/list_test.txt

  python datasets/prepare_indoor6.py --raw datasets/indoor6 --out data/indoor6
Requires pycolmap >= 3.12 (frames API).
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pycolmap

SCENES = ["scene1", "scene2a", "scene3", "scene4a", "scene5", "scene6"]


def write_ply(path, xyz, rgb):
    """Binary PLY with x y z nx ny nz red green blue (the fields scene/dataset_readers.fetchPly reads)."""
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v = np.zeros(len(xyz), dt)
    v["x"], v["y"], v["z"] = xyz.T
    v["red"], v["green"], v["blue"] = rgb.T
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(xyz)
            + "".join(f"property {'float' if dt[n].kind == 'f' else 'uchar'} {n}\n" for n in dt.names)
            + "end_header\n")
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(v.tobytes())


def prepare(raw_root, out_root, sc, threads):
    raw = raw_root / sc
    out = out_root / sc
    if (out / "sparse" / "0" / "points3D.ply").exists():
        print(f"skip {sc}: {out} exists")
        return
    split = {s: [ln.strip() for ln in open(raw / f"{sc}_{s}.txt") if ln.strip()] for s in ("train", "val", "test")}
    colmap2file = {}
    for files in split.values():
        for f in files:
            colmap2file[open(raw / "images" / f.replace(".color.jpg", ".intrinsics.txt")).read().split()[-1]] = f
    role = {f: s for s, files in split.items() for f in files}
    tmp = out_root / "_tmp" / sc
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "model").mkdir(parents=True)
    rec = pycolmap.Reconstruction(str(raw_root / "indoor6-colmap" / sc / "sparse" / "0"))
    for im in list(rec.images.values()):
        f = colmap2file[im.name]  # KeyError = an image outside the released splits
        im.name = f
        if role[f] == "val":  # the map uses the training images only; validation images are not used at all
            rec.deregister_frame(im.frame_id)
    rec.write(str(tmp / "model"))
    out.mkdir(parents=True, exist_ok=True)
    pycolmap.undistort_images(str(out), str(tmp / "model"), str(raw / "images"), num_threads=threads)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        shutil.move(str(out / "sparse" / f), str(out / "sparse" / "0" / f))
    for im in list(rec.images.values()):  # initial points from the training images only
        if rec.exists_frame(im.frame_id) and im.has_pose and role[im.name] == "test":
            rec.deregister_frame(im.frame_id)
    pts = list(rec.points3D.values())
    write_ply(out / "sparse" / "0" / "points3D.ply", np.array([p.xyz for p in pts], np.float32),
              np.array([p.color for p in pts], np.uint8))
    (out / "list_test.txt").write_text("\n".join(split["test"]) + "\n")
    und = pycolmap.Reconstruction(str(out / "sparse" / "0"))
    names = {im.name for im in und.images.values()}
    assert all(t in names for t in split["test"]) and not any(v in names for v in split["val"])
    print(f"{sc}: {len(und.images)} images ({len(split['test'])} test, {len(split['val'])} validation dropped), "
          f"{len(pts)} training-only initial points")
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", nargs="*", default=SCENES)
    ap.add_argument("--threads", type=int, default=-1)
    args = ap.parse_args()
    for sc in args.scenes:
        prepare(Path(args.raw), Path(args.out), sc, args.threads)


if __name__ == "__main__":
    main()
