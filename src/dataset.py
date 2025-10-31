import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    def __init__(self, df, transform=None, apply_clahe=True):
        self.df = df
        self.transform = transform
        self.apply_clahe = apply_clahe
        self.label_to_idx = {
            'Healthy': 0,
            'Mild DR': 1,
            'Moderate DR': 2,
            'Proliferate DR': 3,
            'Severe DR': 4
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        label = self.label_to_idx[row["label"]]
        image = Image.open(img_path).convert("RGB")

        if self.apply_clahe:
            img_array = np.array(image)
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            merged = cv2.merge((cl, a, b))
            image = Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

        if self.transform:
            image = self.transform(image)

        return image, label
