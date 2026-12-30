"""Memmap-backed face dataset + augmentation transforms."""
import csv
import io
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class MemmapFaceDataset(Dataset):
    """Loads face crops from a uint8 memmap and a manifest CSV.

    Opens the memmap lazily so the dataset can be pickled for
    multiprocessing DataLoader workers on Windows.
    """

    def __init__(self, memmap_path, csv_path, transform=None):
        self.memmap_path = memmap_path
        self.transform = transform
        self.labels, self.video_ids, self.methods = [], [], []
        with open(csv_path, newline='') as f:
            for row in csv.DictReader(f):
                self.labels.append(int(row['label']))
                self.video_ids.append(row['video_id'])
                self.methods.append(row.get('method', ''))
        self.n = len(self.labels)
        self._data = None

    @property
    def data(self):
        if self._data is None:
            self._data = np.memmap(self.memmap_path, dtype=np.uint8, mode='r',
                                   shape=(self.n, 224, 224, 3))
        return self._data

    def __len__(self):
        return self.n

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_data'] = None
        return state

    def __getitem__(self, idx):
        img = torch.from_numpy(np.array(self.data[idx])).permute(2, 0, 1).float().div_(255.0)
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx], idx


class SyntheticDataset(Dataset):
    """Random tensors for benchmarking (no disk I/O)."""
    def __init__(self, n=46000):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return torch.randn(3, 224, 224), idx % 2, idx


# ---- augmentation helpers (operate on CHW float tensors) ----

class JPEGAug:
    """Random JPEG re-compression."""
    def __init__(self, quality=(40, 95), p=0.5):
        self.lo, self.hi = quality
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        pil = TF.to_pil_image(img)
        buf = io.BytesIO()
        pil.save(buf, format='JPEG', quality=random.randint(self.lo, self.hi))
        buf.seek(0)
        return TF.to_tensor(Image.open(buf))


class ColorJitter:
    """torchvision-style color jitter (brightness/contrast/saturation/hue)."""
    def __init__(self, s=0.4):
        from torchvision.transforms import ColorJitter as CJ
        self.t = CJ(brightness=s, contrast=s, saturation=s, hue=min(s, 0.1))

    def __call__(self, img):
        return self.t(img)


class Compose:
    def __init__(self, ts):
        self.ts = ts

    def __call__(self, img):
        for t in self.ts:
            img = t(img)
        return img


class RandomHFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        return TF.hflip(img) if random.random() < self.p else img


def build_train_transform(color_jitter=0.4, jpeg_aug=False):
    ts = [RandomHFlip(), ColorJitter(color_jitter)]
    if jpeg_aug:
        ts.append(JPEGAug())
    return Compose(ts)


def build_val_transform():
    return None
