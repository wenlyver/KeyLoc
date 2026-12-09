"""KeyLoc localization: top-1 cosine matching of query SuperPoint keypoints to the landmarks, then PnP-RANSAC
(PoseLib) on the 2D-3D matches. topk_match and get_intrinsic are from STDLoc (https://github.com/zju3dv/STDLoc, MIT).
"""
import numpy as np
import torch
import torch.nn.functional as F

from utils.graphics_utils import fov2focal
from utils.pose_utils import solve_pose


def topk_match(corr_matrix, topk, thr=-1):
    """corr_matrix: (B, N, M). For every row, the top-k columns with a value > thr."""
    N_im = corr_matrix.shape[-2]
    val, idx = torch.topk(corr_matrix, topk, dim=-1)
    val_flattened = val.flatten(1)
    idx_flattened = idx.flatten(1)
    mask = val_flattened > thr
    arange_tensor = torch.arange(N_im, device=corr_matrix.device)
    idx_im = arange_tensor[None].repeat(corr_matrix.shape[0], topk)[mask]
    idx_gs = idx_flattened[mask]
    return idx_im, idx_gs, val_flattened[mask]


def get_intrinsic(fovx, fovy, width, height):
    """Pinhole K from the field of view, principal point at the image centre."""
    return np.array([[fov2focal(fovx, width), 0.0, width / 2],
                     [0.0, fov2focal(fovy, height), height / 2],
                     [0.0, 0.0, 1.0]], dtype=np.float32)


class Localizer:
    def __init__(self, xyz, descriptors, extractor, config):
        """xyz (L, 3), descriptors (L, D): the landmarks; config: the 'localization' block of the dataset config."""
        self.cfg = config
        self.extractor = extractor
        # PnP sees the positions in float32 precision, as in the paper's evaluation
        self.xyz = torch.as_tensor(xyz, dtype=torch.float32).cpu().numpy().astype(np.float64)
        self.desc = F.normalize(torch.as_tensor(descriptors, dtype=torch.float32).cuda(), dim=-1)

    @torch.no_grad()
    def localize(self, image, fovx, fovy):
        """image: (3, H, W) RGB in [0, 1] at its native resolution. Returns the world-to-camera pose (4 x 4), the
        number of matches and the number of PnP inliers."""
        H, W = image.shape[-2:]
        K = get_intrinsic(fovx, fovy, W, H).astype(np.float64)
        f = self.extractor.detect_and_compute(image[None].cuda(), top_k=self.cfg["num_keypoints"])[0]
        desc = F.normalize(f["descriptors"], dim=-1)
        im_idx, lm_idx, _ = topk_match((desc @ self.desc.T)[None], 1, thr=self.cfg["match_threshold"])
        p2d = (f["keypoints"][im_idx, :2].float() + 0.5).cpu().numpy().astype(np.float64)
        p3d = self.xyz[lm_idx.cpu().numpy()]
        pose, inliers = solve_pose(p2d, p3d, K, "poselib", self.cfg["reprojection_error"], self.cfg["confidence"],
                                   self.cfg["max_iterations"], self.cfg["min_iterations"])
        return pose, int(p2d.shape[0]), int(len(inliers))
