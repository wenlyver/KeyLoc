"""Build KeyLoc landmarks for a trained 3DGS map (training views only).

Example:
  python build_landmarks.py -m output/7scenes/chess --cfg configs/keyloc_7scenes.yaml
  python build_landmarks.py -m output/cambridge/KingsCollege --cfg configs/keyloc_cambridge.yaml \
      --masks <scene>/processed/masks.pkl
Writes <out>/landmarks.npz (xyz, descriptors, n_obs) and <out>/report.json; <out> defaults to <map>/keyloc.
"""
import os
import pickle
import sys
from argparse import ArgumentParser

import torch
import yaml

from arguments import ModelParams, get_combined_args
from encoders.superpoint import SuperPoint
from keyloc.data import camera_infos, camera_loader
from keyloc.landmarks import LandmarkParams, build_landmarks, save_landmarks
from scene.gaussian_model import GaussianModel
from utils.system_utils import searchForMaxIteration


def main():
    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    parser.add_argument("--cfg", required=True, help="dataset config (configs/keyloc_*.yaml)")
    parser.add_argument("--iteration", default=-1, type=int, help="map iteration (-1: latest)")
    parser.add_argument("--masks", default=None, help="Cambridge: masks.pkl of the training images")
    parser.add_argument("--depth_dir", default=None,
                        help="use external depth maps instead of the 3DGS median depth (see keyloc/landmarks.py)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=4, help="image-decoding processes")
    args = get_combined_args(parser)
    # get_combined_args drops command-line options left at None
    masks_path, depth_dir, out = (getattr(args, k, None) for k in ("masks", "depth_dir", "out"))
    dataset = model.extract(args)
    cfg = yaml.safe_load(open(args.cfg))
    params = LandmarkParams(**cfg.get("landmarks", {}))
    torch.set_grad_enabled(False)

    gaussians = None
    if depth_dir is None:
        it = searchForMaxIteration(os.path.join(dataset.model_path, "point_cloud")) if args.iteration == -1 \
            else args.iteration
        gaussians = GaussianModel(dataset.sh_degree)
        gaussians.load_ply(os.path.join(dataset.model_path, "point_cloud", f"iteration_{it}", "point_cloud.ply"))
        print(f"map {dataset.model_path} iteration {it}: {gaussians.get_xyz.shape[0]} Gaussians")
    masks = pickle.load(open(masks_path, "rb")) if masks_path else None

    infos = camera_infos(dataset, "train")
    print(f"{len(infos)} training views, masks {masks_path}, depth {depth_dir or '3DGS median depth'}")
    extractor = SuperPoint(**cfg.get("superpoint", {})).cuda().eval()
    xyz, desc, n_obs, report = build_landmarks(infos, gaussians, extractor, params, masks=masks,
                                               depth_dir=depth_dir,
                                               loader=camera_loader(dataset, infos, args.workers))
    report.update({"map": dataset.model_path, "masks": masks_path, "depth_dir": depth_dir})
    out = out or os.path.join(dataset.model_path, "keyloc")
    save_landmarks(out, xyz, desc, n_obs, report)
    print(f"{report['landmarks']} landmarks -> {out}")


if __name__ == "__main__":
    sys.exit(main())
