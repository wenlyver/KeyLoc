"""SuperPoint keypoints and descriptors (DeTone et al., CVPRW 2018).

The network architecture and the pretrained weights (superpoint_v1.pth) are from Magic Leap
(https://github.com/magicleap/SuperGluePretrainedNetwork) and are released under the Magic Leap license, for
non-commercial research use only. The weights are not part of this repository: scripts/download_weights.sh fetches
them. The sparse detection (NMS, border removal, top-k, bilinear descriptor sampling) follows LightGlue
(https://github.com/cvg/LightGlue, Apache-2.0).

detect_and_compute() returns, per image, integer pixel keypoints (x, y) = (column, row) of the 8x upsampled score
map, their scores (sorted, highest first when top_k is set) and L2-normalised 256-d descriptors. Callers add 0.5 to
get pixel-centre coordinates.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms.functional import rgb_to_grayscale

WEIGHTS = Path(__file__).resolve().parent / "weights" / "superpoint_v1.pth"


def simple_nms(scores, nms_radius: int):
    """Non-maximum suppression of a (B, H, W) score map (two refinement passes)."""
    def max_pool(x):
        return F.max_pool2d(x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


def sample_descriptors(keypoints, descriptors, s: int = 8):
    """Bilinear descriptor at integer pixel keypoints (B, N, 2) from a (B, C, H/s, W/s) map, L2-normalised."""
    b, c, h, w = descriptors.shape
    keypoints = (keypoints + 0.5) / (keypoints.new_tensor([w, h]) * s)
    keypoints = keypoints * 2 - 1
    descriptors = F.grid_sample(descriptors, keypoints.view(b, 1, -1, 2), mode="bilinear", align_corners=False)
    return F.normalize(descriptors.reshape(b, c, -1), p=2, dim=1)


class SuperPoint(nn.Module):
    def __init__(self, nms_radius=4, detection_threshold=0.0, remove_borders=4, weights=WEIGHTS):
        super().__init__()
        self.nms_radius = nms_radius
        self.detection_threshold = detection_threshold
        self.remove_borders = remove_borders
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, 256, kernel_size=1, stride=1, padding=0)
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"{weights} not found: run scripts/download_weights.sh")
        self.load_state_dict(torch.load(str(weights), map_location="cpu"))

    def _backbone(self, x):
        x = self.relu(self.conv1a(x))
        x = self.pool(self.relu(self.conv1b(x)))
        x = self.relu(self.conv2a(x))
        x = self.pool(self.relu(self.conv2b(x)))
        x = self.relu(self.conv3a(x))
        x = self.pool(self.relu(self.conv3b(x)))
        x = self.relu(self.conv4a(x))
        return self.relu(self.conv4b(x))

    @torch.inference_mode()
    def detect_and_compute(self, image, top_k=None):
        """image: (B, 3, H, W) RGB in [0, 1]. Returns a list of dicts {keypoints (N, 2), scores (N,),
        descriptors (N, 256)}, one per image."""
        x = self._backbone(rgb_to_grayscale(image.to(self.conv1a.weight.device)))

        scores = F.softmax(self.convPb(self.relu(self.convPa(x))), 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
        descriptors_dense = F.normalize(self.convDb(self.relu(self.convDa(x))), p=2, dim=1)

        scores = simple_nms(scores, self.nms_radius)
        if self.remove_borders:
            pad = self.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1

        out = []
        for i in range(b):
            idx = torch.where(scores[i] > self.detection_threshold)
            k = torch.stack(idx, dim=-1).flip(1).float()  # (row, col) -> (x, y)
            s = scores[i][idx]
            if top_k is not None and top_k < len(k):
                s, order = torch.topk(s, top_k, dim=0, sorted=True)
                k = k[order]
            d = sample_descriptors(k[None], descriptors_dense[i, None], 8)
            out.append({"keypoints": k, "scores": s, "descriptors": d.squeeze(0).transpose(0, 1)})
        return out
