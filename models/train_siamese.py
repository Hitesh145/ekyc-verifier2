import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.siamese_model import SiameseNetwork
from models.embedding_model import embedding_model
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import transforms
from utils.pair_generator import generate_siamese_pairs

class SiameseDataset(Dataset):
    def __init__(self, pairs, transform):
        self.pairs = pairs  # List of (img1_path, img2_path, label)
        self.transform = transform

    def __getitem__(self, idx):
        img1_path, img2_path, label = self.pairs[idx]
        img1 = self.transform(Image.open(img1_path).convert('RGB'))
        img2 = self.transform(Image.open(img2_path).convert('RGB'))
        return img1, img2, torch.tensor(label, dtype=torch.float32)

    def __len__(self):
        return len(self.pairs)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Generate training pairs
pairs = generate_siamese_pairs("data/Duplication_Dataset/train", num_pairs=1000, seed=42) #DATASET SIZE is 1000 currently and can be changed
dataset = SiameseDataset(pairs, transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SiameseNetwork(embedding_model).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
for epoch in range(5):
    for img1, img2, label in loader:
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)
        score = model(img1, img2)
        loss = criterion(score, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Save model
torch.save(model.state_dict(), "models/siamese_model.pth")
print("✅ Siamese model saved to models/siamese_model.pth")