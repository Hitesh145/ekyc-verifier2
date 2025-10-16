# training/forgery_dataset.py
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import os
import torch

class ForgeryDataset(Dataset):
    def __init__(self, csv_path, root_dir):
        self.data = pd.read_csv(csv_path, header=None, names=["filename", "label"])
        self.root_dir = root_dir
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        img_rel_path = self.data.iloc[idx]["filename"].replace("/", os.sep)
        img_path = os.path.join(self.root_dir, img_rel_path)

        print("Loading image from:", img_path)
        if not os.path.exists(img_path):
            print(f"Missing file: {img_path}")
            return self.__getitem__((idx + 1) % len(self.data))  # Skip to next

        label = 1 if self.data.iloc[idx]["label"] == "real" else 0
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)