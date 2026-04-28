import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class PairedTransformWrapper:
    """Apply same transforms to paired images by syncing RNG state."""

    def __init__(self, transform_compose):
        self.transform_compose = transform_compose

    def __call__(self, img1, img2):
        if self.transform_compose is None:
            return img1, img2

        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state()

        t1 = self.transform_compose(img1)

        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)

        t2 = self.transform_compose(img2)
        return t1, t2


class RBDocPairedDataset(Dataset):
    """Paired dataset for document restoration.

    Reads paired image paths from {split}.txt files in the format:
        clear/<id>.jpg degrade/<id>.jpg
    """

    def __init__(self, root, split='train', image_size=256):
        self.root_dir = Path(root).expanduser().resolve()
        self.split = split

        txt_path = self.root_dir / f"{split}.txt"
        self.pairs = []
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    clear_rel, degrade_rel = line.split()
                    self.pairs.append((clear_rel, degrade_rel))

        print(f"Loaded {split} dataset: {len(self.pairs)} pairs from {txt_path}")

        self.transform = PairedTransformWrapper(transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # → [-1, 1]
        ]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        clear_rel, degrade_rel = self.pairs[idx]
        clear_path = self.root_dir / clear_rel
        degrade_path = self.root_dir / degrade_rel

        clear_img = self._read_img(clear_path)
        degrade_img = self._read_img(degrade_path)

        clear_t, degrade_t = self.transform(clear_img, degrade_img)
        return {'x_0': clear_t, 'x_T': degrade_t, 'index': idx}

    @staticmethod
    def _read_img(path):
        with Image.open(path) as img:
            return img.convert("RGB").copy()


def create_dataloader(root, split='train', image_size=256, batch_size=16,
                      num_workers=4, shuffle=True, drop_last=True):
    dataset = RBDocPairedDataset(root=root, split=split, image_size=image_size)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, drop_last=drop_last
    )
    return loader
