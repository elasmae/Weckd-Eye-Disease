import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split

from src.dataset import ImageDataset
from src.model import AttentionResNet
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import set_seed, prepare_device

set_seed(42)
device = prepare_device()

# Build dataframe from data/raw/
base_path = 'data/raw'
categories = ['Healthy', 'Mild DR', 'Moderate DR', 'Proliferate DR', 'Severe DR']

image_paths, labels = [], []
for cat in categories:
    folder = os.path.join(base_path, cat)
    if not os.path.exists(folder):
        continue
    for img_name in os.listdir(folder):
        image_paths.append(os.path.join(folder, img_name))
        labels.append(cat)

df = pd.DataFrame({'image_path': image_paths, 'label': labels})
print(f"Loaded {len(df)} images.")

# Split dataset
train_df, test_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = ImageDataset(train_df, train_tf)
test_dataset = ImageDataset(test_df, test_tf)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

classes = ['Healthy', 'Mild DR', 'Moderate DR', 'Proliferate DR', 'Severe DR']

m1 = AttentionResNet()
train_model(m1, train_loader, is_first=True, epochs=10, lr=1e-4, device=device)

m2 = AttentionResNet()
train_model(m2, train_loader, teacher=m1, T=3.0, alpha=0.8, epochs=10, lr=1e-4, device=device)

evaluate_model(m2, test_loader, classes, device=device)
