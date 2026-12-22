"""Dataset for DR grading, kept in a .py file so DataLoader workers (num_workers > 0)
work inside Jupyter on Windows. Identical augmentation to the E1 notebook version."""

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DRDataset(Dataset):

    def __init__(self, df, train, res):
        self.paths = df["cache_path"].tolist()
        self.labels = df["label"].to_numpy().astype(np.int64)

        if train:
            self.tf = T.Compose([
                T.RandomResizedCrop(res, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(20, interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.03),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((res, res)),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])