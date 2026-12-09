"""KeyLoc landmark construction (Sec. 4 of the paper).

Training views are processed one at a time, in image-name order. Per view:
  1. SuperPoint keypoints (top num_keypoints) and their depth (median depth of the 3DGS map, or an external depth map).
  2. Existing landmarks are projected into the view and kept if they are in the image (and the mask) and pass the
     visibility test |z - D| <= visibility_tol * D, with D the depth at the projected pixel.
  3. Association (Eq. 2): a keypoint joins a visible landmark if it lies within `radius` px of its projection, its
     descriptor has cosine >= `min_cos` with the landmark descriptor (normalised mean of its observations), and the
     two are mutually best. A landmark takes at most one keypoint per view.
  4. Every keypoint that is not associated and has a valid depth starts a new landmark at its unprojection.
Then landmarks with >= min_obs observations are refined by robust Gauss-Newton on their reprojection error against
the known training poses (Eq. 3; Huber at `huber` px, `iters` iterations, step halving; the initial position is kept
if refinement does not lower the cost), and the depth check (Eq. 4) drops those that moved by more than
`max_shift` x their median observation depth. The descriptor of a landmark is the normalised mean of the
descriptors of its observations.
"""
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from keyloc.depth import median_depth_at_pixels, render_meta
from utils.graphics_utils import fov2focal

CHUNK = 8192
# Tracks whose 3D position is undetermined by their observations (smallest eigenvalue of the normal matrix ~ 0)
# are dropped. The paper's KeyLoc applies no other conditioning test: this limit only removes degenerate tracks.
CONDITIONING_LIMIT = 1e9


@dataclass
class LandmarkParams:
    num_keypoints: int = 2048   # SuperPoint keypoints per training view
    radius: float = 6.0         # r, px: keypoint search radius around a projected landmark
    min_cos: float = 0.5        # tau_cos: cosine gate between keypoint and landmark descriptors
    visibility_tol: float = 0.05  # relative depth tolerance of the visibility test
    min_obs: int = 3            # observations needed to keep a landmark
    huber: float = 2.0          # px
    iters: int = 15             # Gauss-Newton iterations
    max_shift: float = 0.02     # delta: depth check, x median observation depth


def view_pose(view, W, H):
    """World-to-camera rotation and translation (float32, cuda) and (fx, fy, cx, cy) of a training view."""
    R = torch.tensor(view.R.T, dtype=torch.float32, device="cuda")
    t = torch.tensor(view.T, dtype=torch.float32, device="cuda")
    return R, t, (fov2focal(view.FoVx, W), fov2focal(view.FoVy, H), W / 2.0, H / 2.0)


def gauss_newton(X0, obs_l, Rs, ts, fs, cs, uv, iters, huber, damping=1e-4):
    """Robust (Huber) Gauss-Newton on all landmarks at once. obs_l: landmark id per observation; Rs / ts / fs / cs:
    per-observation rotation, translation, focal (fx, fy) and principal point; uv: observed pixel. Returns X,
    cost(X0), cost(X), the smallest eigenvalue of the per-observation normal matrix at X and the RMS reprojection
    error (px) at X."""
    N = X0.shape[0]

    def residuals(X):
        Xc = torch.einsum("nij,nj->ni", Rs, X[obs_l]) + ts
        z = Xc[:, 2].clamp_min(1e-6)
        proj = torch.stack([fs[:, 0] * Xc[:, 0] / z + cs[:, 0], fs[:, 1] * Xc[:, 1] / z + cs[:, 1]], -1)
        return proj - uv, Xc, z

    def robust_cost(r):
        e = r.norm(dim=1)
        c = torch.where(e <= huber, 0.5 * e ** 2, huber * (e - 0.5 * huber))
        return torch.zeros(N, device="cuda", dtype=r.dtype).index_add_(0, obs_l, c)

    def jacobian(Xc, z):
        zero = torch.zeros_like(z)
        Jp = torch.stack([torch.stack([fs[:, 0] / z, zero, -fs[:, 0] * Xc[:, 0] / z ** 2], -1),
                          torch.stack([zero, fs[:, 1] / z, -fs[:, 1] * Xc[:, 1] / z ** 2], -1)], 1)  # (M, 2, 3)
        return Jp @ Rs  # d proj / d X (world)

    cnt = torch.zeros(N, device="cuda").index_add_(0, obs_l, torch.ones_like(obs_l, dtype=torch.float32)).double()
    X = X0.clone()
    cost0 = robust_cost(residuals(X)[0])
    cost = cost0.clone()
    for _ in range(iters):
        r, Xc, z = residuals(X)
        e = r.norm(dim=1)
        w = torch.where(e <= huber, torch.ones_like(e), huber / e.clamp_min(1e-12))
        J = jacobian(Xc, z)
        Hm = torch.zeros(N, 3, 3, device="cuda", dtype=X.dtype).index_add_(
            0, obs_l, w[:, None, None] * J.transpose(1, 2) @ J)
        g = torch.zeros(N, 3, device="cuda", dtype=X.dtype).index_add_(
            0, obs_l, w[:, None] * (J.transpose(1, 2) @ r[:, :, None])[..., 0])
        lam = damping * Hm.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-12)
        Hd = Hm + lam[:, None, None] * torch.eye(3, device="cuda", dtype=X.dtype)
        ok = cnt >= 1
        dX = torch.zeros_like(X)
        dX[ok] = -torch.linalg.solve(Hd[ok], g[ok][:, :, None])[..., 0]
        done = torch.zeros(N, dtype=torch.bool, device="cuda")
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):  # step halving: first scale that lowers the cost
            Xn = X + step * dX
            cn = robust_cost(residuals(Xn)[0])
            better = (cn < cost) & ~done
            X = torch.where(better[:, None], Xn, X)
            cost = torch.where(better, cn, cost)
            done |= better
            if bool(done.all()):
                break
    r, Xc, z = residuals(X)
    J = jacobian(Xc, z)
    Hm = torch.zeros(N, 3, 3, device="cuda", dtype=X.dtype).index_add_(0, obs_l, J.transpose(1, 2) @ J)
    eig_min = torch.linalg.eigvalsh(Hm / cnt.clamp_min(1)[:, None, None])[:, 0]
    rms = torch.sqrt(torch.zeros(N, device="cuda", dtype=r.dtype).index_add_(0, obs_l, (r ** 2).sum(1))
                     / cnt.clamp_min(1))
    return X, cost0, cost, eig_min, rms


def query_mask(masks, name, img):
    """Cambridge: (object, sky, distortion) masks of a training view at the image size. Returns the masked image
    (objects and borders black, sky 0) and the validity mask (all three)."""
    m = torch.stack([torch.as_tensor(x).float().cuda() for x in masks[name][:3]])
    if m.shape[-2:] != img.shape[-2:]:
        m = F.interpolate(m[None], size=img.shape[-2:], mode="bilinear", align_corners=False)[0]
    m = m > 0.5
    masked = img * (m[0] & m[2])[None]
    masked[(~m[1]).expand(3, -1, -1)] = 0
    return masked, m.all(0)


@torch.no_grad()
def build_landmarks(views, gaussians, extractor, params=LandmarkParams(), masks=None, depth_dir=None,
                    loader=None, log_every=200):
    """views: training cameras in processing order, each with .image_name, .R, .T, .FoVx, .FoVy, and (when no loader
    is given) .original_image. loader: optional iterable of the same cameras with their images (prefetching).
    depth_dir: optional external depth, <depth_dir>/<image name with '/' -> '__', no extension>.npy, float32 H x W at
    the image resolution (NaN or <= 0 = invalid), used instead of the 3DGS median depth.
    Returns xyz (L, 3) float64, descriptors (L, D) float32 (unit norm), n_obs (L,) and a report dict; landmarks are
    sorted by number of observations (descending), then RMS reprojection error."""
    p = params
    t_start = time.perf_counter()
    TX = torch.zeros(0, 3, dtype=torch.float64, device="cuda")  # anchor position of every landmark
    TD = None  # (landmarks, D) descriptor sums
    TN = torch.zeros(0, dtype=torch.long, device="cuda")  # observations
    obs = {"t": [], "v": [], "uv": []}
    poses = []
    n_keypoints, n_with_depth, n_assigned = 0, 0, 0
    stream = loader if loader is not None else views
    for vi, view in enumerate(tqdm(stream, total=len(views), desc="landmarks")):
        img = view.original_image[0:3].float().cuda()
        H, W = img.shape[-2:]
        query, mask = img, None
        if masks is not None:
            query, mask = query_mask(masks, view.image_name, img)
        f = extractor.detect_and_compute(query[None], top_k=p.num_keypoints)[0]
        kps, kdesc = f["keypoints"], f["descriptors"]
        if kps.shape[0] == 0:
            poses.append(None)
            continue
        kp = kps[:, :2].float() + 0.5
        kdesc = F.normalize(kdesc.float(), dim=-1)
        if TD is None:
            TD = torch.zeros(0, kdesc.shape[1], dtype=torch.float32, device="cuda")
        K = kp.shape[0]
        R, t, (fx, fy, cx, cy) = view_pose(view, W, H)
        poses.append((R, t, fx, fy, cx, cy))
        kpx = kp[:, 0].floor().long().clamp(0, W - 1)
        kpy = kp[:, 1].floor().long().clamp(0, H - 1)
        flat_k = kpy * W + kpx
        kp_ok = torch.ones(K, dtype=torch.bool, device="cuda") if mask is None else mask[kpy, kpx]

        # project the existing landmarks
        cand = torch.zeros(0, dtype=torch.long, device="cuda")
        if TX.shape[0] > 0:
            cam = TX.float() @ R.T + t
            z = cam[:, 2]
            u = fx * cam[:, 0] / z.clamp_min(1e-6) + cx
            v = fy * cam[:, 1] / z.clamp_min(1e-6) + cy
            px = torch.round(torch.nan_to_num(u, nan=-1.0)).long()
            py = torch.round(torch.nan_to_num(v, nan=-1.0)).long()
            vis = (z > 1e-6) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            if mask is not None:
                vis &= mask[py.clamp(0, H - 1), px.clamp(0, W - 1)]
            cand = torch.nonzero(vis)[:, 0]
        flat_c = py[cand] * W + px[cand] if cand.numel() else torch.zeros(0, dtype=torch.long, device="cuda")
        pixels = torch.unique(torch.cat([flat_k, flat_c]))

        # depth at the keypoints and at the projected landmarks
        if depth_dir is None:
            _, _, meta = render_meta(gaussians, view, W, H)
            d_pix = median_depth_at_pixels(meta, pixels, W, H)
        else:
            dmap = np.load(os.path.join(depth_dir, os.path.splitext(view.image_name)[0].replace("/", "__") + ".npy"))
            if dmap.shape != (H, W):
                raise ValueError(f"{view.image_name}: depth {dmap.shape} != image {(H, W)}")
            d_pix = torch.from_numpy(np.ascontiguousarray(dmap, dtype=np.float32)).cuda().view(-1)[pixels].double()
            d_pix[~(torch.isfinite(d_pix) & (d_pix > 0))] = float("nan")
        dk = d_pix[torch.searchsorted(pixels, flat_k)].float()

        # visibility test and one-to-one association
        assigned_kp = torch.zeros(K, dtype=torch.bool, device="cuda")
        if cand.numel():
            dc = d_pix[torch.searchsorted(pixels, flat_c)].float()
            cand = cand[torch.isfinite(dc) & ((z[cand] - dc).abs() <= p.visibility_tol * dc)]
        if cand.numel():
            uvc = torch.stack([u[cand], v[cand]], -1)
            tdesc = F.normalize(TD[cand], dim=-1)
            n = cand.numel()
            row_best = torch.full((n,), -2.0, device="cuda")
            row_j = torch.zeros(n, dtype=torch.long, device="cuda")
            col_best = torch.full((K,), -2.0, device="cuda")
            col_i = torch.full((K,), -1, dtype=torch.long, device="cuda")
            for c0 in range(0, n, CHUNK):
                c1 = min(n, c0 + CHUNK)
                ni, nj = torch.nonzero(torch.cdist(uvc[c0:c1], kp) <= p.radius, as_tuple=True)
                if ni.numel() == 0:
                    continue
                sim = torch.full((c1 - c0, K), -2.0, device="cuda")
                sim[ni, nj] = (tdesc[c0 + ni] * kdesc[nj]).sum(1)  # cosine, only for pairs within the radius
                rb, rj = sim.max(1)
                row_best[c0:c1], row_j[c0:c1] = rb, rj
                cb, ci = sim.max(0)
                upd = cb > col_best
                col_best[upd] = cb[upd]
                col_i[upd] = ci[upd] + c0
            mutual = (row_best >= p.min_cos) & (col_i[row_j] == torch.arange(n, device="cuda"))
            ti, kj = cand[mutual], row_j[mutual]
            assigned_kp[kj] = True
            TN[ti] += 1
            TD[ti] += kdesc[kj]
            obs["t"].append(ti)
            obs["v"].append(torch.full((ti.numel(),), vi, device="cuda", dtype=torch.long))
            obs["uv"].append(kp[kj])

        # new landmarks from the unassigned keypoints with a depth
        new = ~assigned_kp & torch.isfinite(dk) & kp_ok
        nn = int(new.sum())
        if nn:
            d = dk[new].double()
            xc = torch.stack([(kp[new, 0].double() - cx) / fx * d, (kp[new, 1].double() - cy) / fy * d, d], -1)
            Xw = (xc - t.double()) @ R.double()  # R is world -> camera: X = R^T (xc - t)
            base = TX.shape[0]
            TX = torch.cat([TX, Xw])
            TD = torch.cat([TD, kdesc[new]])
            TN = torch.cat([TN, torch.ones(nn, dtype=torch.long, device="cuda")])
            obs["t"].append(torch.arange(base, base + nn, device="cuda"))
            obs["v"].append(torch.full((nn,), vi, device="cuda", dtype=torch.long))
            obs["uv"].append(kp[new])
        n_keypoints += K
        n_with_depth += int(torch.isfinite(dk).sum())
        n_assigned += int(assigned_kp.sum())
        if log_every and vi % log_every == 0:
            tqdm.write(f"view {vi}: {K} keypoints, {int(assigned_kp.sum())} associated, {nn} new, "
                       f"{TX.shape[0]} landmarks")

    if TX.shape[0] == 0:
        raise RuntimeError("no landmark: no keypoint with a valid depth in any view")
    t_loop = time.perf_counter() - t_start

    # refinement and depth check on the landmarks with >= min_obs observations
    obs_t, obs_v, obs_uv = torch.cat(obs["t"]), torch.cat(obs["v"]), torch.cat(obs["uv"]).double()
    N = TX.shape[0]
    sel = torch.nonzero(TN >= p.min_obs)[:, 0]
    remap = torch.full((N,), -1, dtype=torch.long, device="cuda")
    remap[sel] = torch.arange(sel.numel(), device="cuda")
    use = remap[obs_t] >= 0
    ol, ov, ouv = remap[obs_t[use]], obs_v[use], obs_uv[use]
    valid = [i for i in range(len(poses)) if poses[i] is not None]
    Rs = torch.stack([poses[i][0] for i in valid]).double()
    ts = torch.stack([poses[i][1] for i in valid]).double()
    fc = torch.tensor([list(poses[i][2:6]) for i in valid], device="cuda", dtype=torch.float64)
    vmap = torch.full((len(poses),), -1, dtype=torch.long, device="cuda")
    vmap[torch.tensor(valid, device="cuda")] = torch.arange(len(valid), device="cuda")
    k = vmap[ov]
    X0, n_obs = TX[sel], TN[sel]
    X, cost0, cost, eig_min, rms = gauss_newton(X0, ol, Rs[k], ts[k], fc[k, :2], fc[k, 2:], ouv, p.iters, p.huber)
    zc = (torch.einsum("nij,nj->ni", Rs[k], X0[ol]) + ts[k])[:, 2]
    zmed = torch.zeros(sel.numel(), device="cuda", dtype=torch.float64)  # median observation depth per landmark
    srt = torch.argsort(zc)
    srt = srt[torch.argsort(ol[srt], stable=True)]
    uniq, counts = torch.unique_consecutive(ol[srt], return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    zmed[uniq] = zc[srt][starts + (counts - 1) // 2]
    Xf = torch.where((cost < cost0)[:, None], X, X0)
    shift = (Xf - X0).norm(dim=1)
    sd = 1.0 / torch.sqrt((n_obs.double() * eig_min).clamp_min(1e-30))
    determined = sd <= CONDITIONING_LIMIT * zmed
    small = shift <= p.max_shift * zmed
    kept = torch.nonzero(determined & small)[:, 0]
    if kept.numel() == 0:
        raise RuntimeError("no landmark survived the depth check")
    xyz = Xf[kept]
    desc = F.normalize(TD[sel[kept]], dim=-1)
    nk = n_obs[kept]
    order = torch.from_numpy(np.lexsort((rms[kept].cpu().numpy(), -nk.cpu().numpy()))).cuda()  # longest first, then RMS
    report = {"params": asdict(p), "training_views": len(views), "keypoints": n_keypoints,
              "keypoints_with_depth": n_with_depth, "keypoints_associated": n_assigned,
              "candidate_landmarks": N, "landmarks_min_obs": int(sel.numel()),
              "undetermined": int((~determined).sum()), "depth_check_dropped": int((determined & ~small).sum()),
              "landmarks": int(kept.numel()), "observations_median": float(nk.median()),
              "seconds": {"views": round(t_loop, 1), "refinement": round(time.perf_counter() - t_start - t_loop, 1)}}
    return (xyz[order].cpu().numpy().astype(np.float64), desc[order].cpu().numpy().astype(np.float32),
            nk[order].cpu().numpy(), report)


def save_landmarks(out_dir, xyz, desc, n_obs, report):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "landmarks.npz"), xyz=xyz, descriptors=desc, n_obs=n_obs)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def load_landmarks(path):
    """landmarks.npz (or its directory) -> xyz (L, 3) float64, descriptors (L, D) float32."""
    if os.path.isdir(path):
        path = os.path.join(path, "landmarks.npz")
    d = np.load(path)
    return d["xyz"], d["descriptors"]
