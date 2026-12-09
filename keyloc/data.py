"""Cameras of a scene, loaded one at a time (images are decoded only when a view is used)."""
import contextlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import scene.dataset_readers as readers
from utils.camera_utils import loadCam


class _LazyImage:
    """Stand-in for PIL.Image.open in the COLMAP reader: the image is opened only when loadCam needs it."""

    def __init__(self, path):
        self.path = path
        self._im = None

    def _open(self):
        if self._im is None:
            from PIL import Image
            self._im = Image.open(self.path)
            self._im.load()
        return self._im

    @property
    def size(self):
        return self._open().size

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self._open())
        return a.astype(dtype) if dtype is not None else a


@contextlib.contextmanager
def _lazy_reader():
    pil = readers.Image
    readers.Image = type("LazyPIL", (), {"open": staticmethod(_LazyImage)})
    try:
        yield
    finally:
        readers.Image = pil


def camera_infos(args, split):
    """CameraInfo list of the 'train' or 'test' split, sorted by image name. args: the map's ModelParams (source
    path, images folder)."""
    with _lazy_reader():
        if split == "test":
            names = readers.read_test_list(args.source_path, readers.find_colmap_dir(args.source_path))
            info = readers.readColmapSceneInfo(args.source_path, args.images, False, images_to_read=names)
            cams = info.test_cameras
        else:
            cams = readers.readColmapSceneInfo(args.source_path, args.images, False).train_cameras
    return sorted(cams, key=lambda c: c.image_name)


class _Views(Dataset):
    def __init__(self, args, infos):
        self.args, self.infos = args, infos

    def __len__(self):
        return len(self.infos)

    def __getitem__(self, i):
        return loadCam(self.args, i, self.infos[i], 1.0)


def camera_loader(args, infos, workers=4):
    """Cameras with their images, in order; images are decoded by `workers` processes a few views ahead."""
    if workers <= 0:
        return (loadCam(args, i, info, 1.0) for i, info in enumerate(infos))
    return DataLoader(_Views(args, infos), batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=4,
                      pin_memory=True, worker_init_fn=lambda _: torch.set_num_threads(1))
