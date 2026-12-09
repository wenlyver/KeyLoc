#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


def psnr(img1, img2):
    mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def get_resolution_from_longest_edge(height, width, longest_edge=640):
    if height > width:
        scale = longest_edge / height
        new_height = longest_edge
        new_width = int(width * scale)
    else:
        scale = longest_edge / width
        new_width = longest_edge
        new_height = int(height * scale)
    return new_height, new_width
