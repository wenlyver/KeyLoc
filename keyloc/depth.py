"""Median depth of a 3DGS map at given pixels.

The median depth of a pixel is the depth of the Gaussian at which the accumulated transmittance first drops to 0.5
(front to back); a pixel whose transmittance never reaches 0.5 has no median depth (NaN). It is computed only at the
requested pixels: gsplat's rasterize_to_indices_in_range, seeded with transmittance 1 at those pixels and 0
elsewhere, lists every contributing (Gaussian, pixel) pair; alpha is recomputed as in gsplat (opacity times the 2D
Gaussian, clamped at 0.999) and the transmittance is a per-pixel cumulative product in depth order.

Requires gsplat 1.4.0 (rasterization with render_mode="ED", rasterize_mode="antialiased").
"""
import numpy as np
import torch
from gsplat import rasterization, rasterize_to_indices_in_range


@torch.no_grad()
def render_meta(gaussians, view, W, H):
    """Rasterize the map for view at W x H; returns the expected depth, the alpha and gsplat's meta."""
    fx = W / (2 * np.tan(view.FoVx * 0.5))
    fy = H / (2 * np.tan(view.FoVy * 0.5))
    K = torch.tensor([[fx, 0, W / 2.0], [0, fy, H / 2.0], [0, 0, 1]], device="cuda", dtype=torch.float32)
    viewmat = view.world_view_transform.transpose(0, 1).cuda()
    depth, alpha, meta = rasterization(
        means=gaussians.get_xyz, quats=gaussians.get_rotation, scales=gaussians.get_scaling,
        opacities=gaussians.get_opacity.squeeze(-1), colors=gaussians.get_features, viewmats=viewmat[None],
        Ks=K[None], width=W, height=H, packed=False, sh_degree=gaussians.active_sh_degree, near_plane=0.01,
        far_plane=10000, render_mode="ED", rasterize_mode="antialiased")
    return depth[0, ..., 0], alpha[0, ..., 0], meta


@torch.no_grad()
def median_depth_at_pixels(meta, pixels, W, H):
    """Median depth (float64, NaN = none) at the given sorted unique flat pixel ids (row * W + col)."""
    trans = torch.zeros(1, H, W, device="cuda")
    trans.view(-1)[pixels] = 1.0
    gid, pid, _ = rasterize_to_indices_in_range(
        0, 2 ** 31 - 1, trans, meta["means2d"], meta["conics"], meta["opacities"], W, H, meta["tile_size"],
        meta["isect_offsets"], meta["flatten_ids"])
    d_med = torch.full((pixels.numel(),), float("nan"), device="cuda", dtype=torch.float64)
    if gid.numel() == 0:
        return d_med
    gid = gid.long() % meta["means2d"].shape[1]
    pid = pid.long()
    z = meta["depths"][0, gid].double()
    # front to back per pixel: sort by depth, then stable by pixel
    order = torch.argsort(z)
    order = order[torch.argsort(pid[order], stable=True)]
    gid, pid, z = gid[order], pid[order], z[order]
    xy = torch.stack([pid % W, pid // W], -1).double() + 0.5
    d = xy - meta["means2d"][0, gid].double()
    c = meta["conics"][0, gid].double()
    sigma = 0.5 * (c[:, 0] * d[:, 0] ** 2 + c[:, 2] * d[:, 1] ** 2) + c[:, 1] * d[:, 0] * d[:, 1]
    a = torch.clamp_max(meta["opacities"][0, gid].double() * torch.exp(-sigma), 0.999)
    upix, counts = torch.unique_consecutive(pid, return_counts=True)
    seg = torch.repeat_interleave(torch.arange(upix.numel(), device="cuda"), counts)
    starts = torch.cumsum(counts, 0) - counts
    lg = torch.log1p(-a)
    excl = torch.cumsum(lg, 0) - lg
    t_before = torch.exp(excl - excl[starts][seg])
    t_after = t_before * (1 - a)
    cross = (t_before > 0.5) & (t_after <= 0.5)
    med = torch.full((upix.numel(),), float("nan"), device="cuda", dtype=torch.float64)
    med[seg[cross]] = z[cross]
    d_med[torch.searchsorted(pixels, upix)] = med
    return d_med
