"""Single-image dataset for AutoencoderKL training.

Loads images from clear/ and degrade/ directories, mixed into one dataset.
"""
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class AEDataset(Dataset):
    """Load clear and degrade images as a single reconstruction dataset.

    Reads {split}.txt and loads both clear/ and degrade/ paths,
    mixing them into one dataset for autoencoder training.
    """

    def __init__(self, root, split='train', image_size=256):
        self.root_dir = Path(root).expanduser().resolve()

        txt_path = self.root_dir / f"{split}.txt"
        self.paths = []
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    clear_rel, degrade_rel = line.split()
                    self.paths.append(clear_rel)
                    self.paths.append(degrade_rel)

        print(f"Loaded AE {split} dataset: {len(self.paths)} images from {txt_path}")

        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # → [-1, 1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rel_path = self.paths[idx]
        full_path = self.root_dir / rel_path
        with Image.open(full_path) as img:
            x = img.convert("RGB").copy()
        return self.transform(x)


def create_ae_dataloader(root, split='train', image_size=256, batch_size=4,
                          num_workers=4, shuffle=True, drop_last=True):
    dataset = AEDataset(root=root, split=split, image_size=image_size)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, drop_last=drop_last
    )
    return loader
