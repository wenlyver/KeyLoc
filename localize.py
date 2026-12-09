"""Localize the test images of a scene with KeyLoc landmarks and evaluate the poses.

Example:
  python localize.py -m output/7scenes/chess --cfg configs/keyloc_7scenes.yaml
Reads <landmarks> (default <map>/keyloc/landmarks.npz); writes <out>/results.json (per query: pose, errors, matches,
inliers, time) and <out>/summary.json (median / mean translation (cm) and rotation (deg) error, recalls).
The map itself is not needed: -m only provides the scene (source path, image folder, resolution) via cfg_args.
"""
import json
import os
import sys
import time
from argparse import ArgumentParser

import numpy as np
import torch
import yaml
from tqdm import tqdm

from arguments import ModelParams, get_combined_args
from encoders.superpoint import SuperPoint
from keyloc.data import camera_infos, camera_loader
from keyloc.landmarks import load_landmarks
from keyloc.localize import Localizer
from utils.pose_utils import cal_pose_error


def summarize(te, ae, thresholds):
    te, ae = np.asarray(te), np.asarray(ae)
    out = {"queries": int(te.size), "median_te_cm": float(np.median(te)), "median_ae_deg": float(np.median(ae)),
           "mean_te_cm": float(np.mean(te)), "mean_ae_deg": float(np.mean(ae))}
    for t_cm, a_deg in thresholds:
        out[f"recall_{t_cm}cm_{a_deg}deg"] = float(np.mean((te <= t_cm) & (ae <= a_deg)) * 100)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    parser.add_argument("--cfg", required=True, help="dataset config (configs/keyloc_*.yaml)")
    parser.add_argument("--landmarks", default=None, help="landmarks.npz or its directory")
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=4, help="image-decoding processes")
    args = get_combined_args(parser)
    # get_combined_args drops command-line options left at None
    lm_arg, out = getattr(args, "landmarks", None), getattr(args, "out", None)
    dataset = model.extract(args)
    cfg = yaml.safe_load(open(args.cfg))
    torch.set_grad_enabled(False)

    lm_path = lm_arg or os.path.join(dataset.model_path, "keyloc")
    xyz, desc = load_landmarks(lm_path)
    extractor = SuperPoint(**cfg.get("superpoint", {})).cuda().eval()
    loc = Localizer(xyz, desc, extractor, cfg["localization"])
    infos = camera_infos(dataset, "test")
    print(f"{xyz.shape[0]} landmarks, {len(infos)} test images")

    results, te, ae = [], [], []
    for cam in tqdm(camera_loader(dataset, infos, args.workers), total=len(infos), desc="localize"):
        t0 = time.perf_counter()
        pose, n_matches, n_inliers = loc.localize(cam.original_image.cuda(), cam.FoVx, cam.FoVy)
        dt = time.perf_counter() - t0
        gt = cam.world_view_transform.transpose(0, 1).cpu().numpy()
        a, t = cal_pose_error(pose, gt)
        te.append(t)
        ae.append(a)
        results.append({"image_name": cam.image_name, "pose_w2c": np.asarray(pose).tolist(),
                        "gt_pose_w2c": gt.tolist(), "translation_error_cm": float(t), "rotation_error_deg": float(a),
                        "matches": n_matches, "inliers": n_inliers, "seconds": dt})

    summary = summarize(te, ae, cfg["evaluation"]["recall_thresholds"])
    summary.update({"map": dataset.model_path, "landmarks": lm_path, "num_landmarks": int(xyz.shape[0])})
    out = out or os.path.join(lm_path if os.path.isdir(lm_path) else os.path.dirname(lm_path), "eval")
    os.makedirs(out, exist_ok=True)
    json.dump(results, open(os.path.join(out, "results.json"), "w"))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
