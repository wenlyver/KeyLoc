# KeyLoc: Keypoints, Not Gaussians, as Landmarks for Visual Relocalization

[Project page](https://wenlyver.github.io/keyloc-reloc/) | [arXiv](https://arxiv.org/abs/2612.05821)

KeyLoc is a coarse-only visual relocalizer for 3D Gaussian Splatting (3DGS) maps. Instead of using Gaussian centers
as landmarks, it builds landmarks from the SuperPoint keypoints of the training views: keypoints are lifted to 3D
with the depth of the map, associated across views, refined by Gauss-Newton and filtered by a depth check. At query
time, a pose is estimated by top-1 descriptor matching and PnP-RANSAC, without rendering.

![KeyLoc overview](assets/pipeline.png)

## Installation

Tested with Python 3.11, CUDA 12.1, PyTorch 2.4.1 and torchvision 0.19.1.

```bash
git clone https://github.com/wenlyver/KeyLoc.git && cd KeyLoc
conda create -n keyloc python=3.11 -y && conda activate keyloc
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-build-isolation git+https://gitlab.inria.fr/bkerbl/simple-knn.git   # needs nvcc
bash scripts/download_weights.sh          # SuperPoint weights (Magic Leap, non-commercial use only)
```

`gsplat` must be version 1.4.0: the median depth (`keyloc/depth.py`) uses its rasterization API.

## Data

Every scene is a folder with `images/`, a COLMAP model in `sparse/0/` and the list of test images
(`list_test.txt`, or `dataset_test.txt` for Cambridge). The scripts below expect the prepared scenes in
`data/<dataset>/<scene>`. Data preparation needs [pycolmap](https://github.com/colmap/pycolmap) >= 3.12.

**7-Scenes and 12-Scenes** use the SfM pseudo ground truth of
[Brachmann et al.](https://github.com/tsattler/visloc_pseudo_gt_limitations). Download the images and the reference
models, then undistort them into the layout above:

```bash
# 7-Scenes images
for s in chess fire heads office pumpkin redkitchen stairs; do
  wget http://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/$s.zip -P datasets/7scenes
  unzip datasets/7scenes/$s.zip -d datasets/7scenes && unzip datasets/7scenes/$s/'*.zip' -d datasets/7scenes/$s
done
# 7-Scenes reference models (pip install gdown)
gdown 1ATijcGCgK84NKB4Mho4_T-P7x8LSL80m -O datasets/7scenes/7scenes_reference_models.zip
unzip datasets/7scenes/7scenes_reference_models.zip -d datasets/7scenes
python datasets/prepare_pgt.py --dataset 7scenes --raw datasets/7scenes \
    --models datasets/7scenes/7scenes_reference_models --out data/7scenes

# 12-Scenes images and reference models
for s in apt1 apt2 office1 office2; do
  wget http://graphics.stanford.edu/projects/reloc/data/$s.zip -P datasets/12scenes
  unzip datasets/12scenes/$s.zip -d datasets/12scenes && unzip datasets/12scenes/$s/'*.zip' -d datasets/12scenes/$s
done
gdown 1u5du-cYp3J3-BfybZVkhvgv0PPua8tud -O datasets/12scenes/12scenes_reference_models.zip
unzip datasets/12scenes/12scenes_reference_models.zip -d datasets/12scenes
python datasets/prepare_pgt.py --dataset 12scenes --raw datasets/12scenes \
    --models datasets/12scenes/12scenes_reference_models --out data/12scenes
```

**Cambridge Landmarks** uses the original ground truth and the preprocessing of
[STDLoc](https://github.com/zju3dv/STDLoc): the NVM model is converted to COLMAP, the images are undistorted and
equalized with CLAHE (`processed/`), and moving objects and the sky are segmented with
[Mask2Former](https://github.com/facebookresearch/Mask2Former) (Swin-L, COCO panoptic) into `processed/masks.pkl`.
The masks are used on the training images only: they exclude masked pixels from the 3DGS training loss
(`train.py --images processed` reads `processed/masks.pkl` automatically) and masked keypoints from landmark construction (`build_landmarks.py --masks`). Query images
use CLAHE without masks.

Mask2Former is needed only for this step. `datasets/preprocess.py` loads it from `submodules/Mask2Former`, relative
to the repository root, so run it from there. We used detectron2 0.6 and Mask2Former at commit `9b0651c`, in the
environment above:

```bash
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
git clone https://github.com/facebookresearch/Mask2Former.git submodules/Mask2Former
pip install -r submodules/Mask2Former/requirements.txt
(cd submodules/Mask2Former/mask2former/modeling/pixel_decoder/ops && sh make.sh)   # CUDA op, needs nvcc
wget -P submodules/Mask2Former https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/panoptic/maskformer2_swin_large_IN21k_384_bs16_100ep/model_final_f07440.pkl
```

Then prepare the five scenes:

```bash
scenes=(KingsCollege OldHospital StMarysChurch ShopFacade GreatCourt); ids=(251342 251340 251294 251336 251291)
for i in "${!scenes[@]}"; do
  wget https://www.repository.cam.ac.uk/bitstream/handle/1810/${ids[i]}/${scenes[i]}.zip -P data/cambridge
  unzip data/cambridge/${scenes[i]}.zip -d data/cambridge
  python datasets/colmap_from_nvm.py --nvm_path data/cambridge/${scenes[i]}/reconstruction.nvm \
      --colmap_path data/cambridge/${scenes[i]}/sparse/0
  python datasets/preprocess.py --source_path data/cambridge/${scenes[i]} --output_folder processed
done
```

**Indoor6** uses the train/test split and the COLMAP poses of the
[Indoor6 release](https://github.com/microsoft/SceneLandmarkLocalization) (scenes 1, 2a, 3, 4a, 5 and 6). The
validation images are not used, and the initial points of the map are triangulated from the training images only.

```bash
python datasets/prepare_indoor6.py --raw datasets/indoor6 --out data/indoor6
```

## Running KeyLoc

One script per dataset trains the 3DGS map, builds the landmarks and localizes the test images:

```bash
bash scripts/run_7scenes.sh            # all scenes, or: bash scripts/run_7scenes.sh chess fire
bash scripts/run_12scenes.sh
bash scripts/run_cambridge.sh
bash scripts/run_indoor6.sh
```

Results are written to `output/<dataset>/<scene>/keyloc/eval/` and summarized at the end of each script. The three
steps can also be run separately:

```bash
# 1. 3DGS map (photometric, 30K iterations, 640 px longest edge); Cambridge: see scripts/run_cambridge.sh
python train.py -s data/7scenes/chess -m output/7scenes/chess --images images --iterations 30000 --data_device cpu
# 2. landmarks from the training views -> output/7scenes/chess/keyloc/landmarks.npz
python build_landmarks.py -m output/7scenes/chess --cfg configs/keyloc_7scenes.yaml
#    Cambridge: add --masks data/cambridge/<scene>/processed/masks.pkl
# 3. localization of the test images and evaluation -> output/7scenes/chess/keyloc/eval/
python localize.py -m output/7scenes/chess --cfg configs/keyloc_7scenes.yaml
```

All datasets use the same landmark and localization parameters (`configs/keyloc_*.yaml` differ only in the recall
thresholds).

**Other depth sources.** KeyLoc uses the map only for depth. `build_landmarks.py --depth_dir <dir>` replaces the
3DGS median depth with external depth maps, one `<image name with '/' replaced by '__', without extension>.npy` per
training image (float32, H x W at the image resolution, NaN or <= 0 for invalid pixels), for instance from
multi-view stereo or a feed-forward depth model.

## Results

Coarse stage only (no rendering at query time). Median and mean errors: translation (cm) / rotation (deg), averaged
over the scenes of each dataset; recalls in %.

| Dataset | Median | Mean | Recall |
|---|---|---|---|
| 7-Scenes | 0.59 / 0.19 | 0.80 / 0.26 | 99.3 / 92.0 / 78.1 (5 cm 5°, 2 cm 2°, 1 cm 1°) |
| 12-Scenes | 0.21 / 0.09 | 0.27 / 0.12 | 100.0 / 99.7 / 97.6 (5 cm 5°, 2 cm 2°, 1 cm 1°) |
| Cambridge Landmarks | 6.19 / 0.11 | 12.3 / 0.19 | 96.2 / 81.4 / 72.2 (50 cm 5°, 15 cm 5°, 10 cm 5°) |
| Indoor6 | 1.35 / 0.26 | 53.1 / 6.42 | 87.9 / 81.9 / 65.5 (10 cm 10°, 5 cm 5°, 2 cm 2°) |

## License

The KeyLoc code is released under the MIT license (`LICENSE`). This repository also contains code derived from
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria, non-commercial research and
evaluation use only) and from [STDLoc](https://github.com/zju3dv/STDLoc) (MIT); the SuperPoint weights are for
non-commercial use only. See `NOTICE` for the license of each part.

## Acknowledgements

The map training and data loading are based on [STDLoc](https://github.com/zju3dv/STDLoc) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting); the map settings (640 px training
resolution, Cambridge Landmarks hyperparameters) follow [ULF-Loc](https://github.com/Cyril-gyd/ULF-Loc), whose
maps the paper's experiments use. The rendering is based on
[gsplat](https://github.com/nerfstudio-project/gsplat) and pose estimation on
[PoseLib](https://github.com/PoseLib/PoseLib). We acknowledge the CINECA award under the ISCRA initiative for the
availability of high-performance computing resources and support.

## Citation

```bibtex
@article{yang2026keyloc,
  title   = {{KeyLoc}: Keypoints, Not Gaussians, as Landmarks for Visual Relocalization},
  author  = {Yang, Wenlei and Mazzucchelli, Alessio and Ricci, Elisa and Costante, Gabriele and Wang, Yiming and
             Felicioni, Simone},
  journal = {arXiv preprint arXiv:2612.05821},
  year    = {2026}
}
```
