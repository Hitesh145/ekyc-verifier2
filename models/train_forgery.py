import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.forgery_dataset import ForgeryDataset
from models.forgery_classifier import ForgeryClassifier
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = ForgeryDataset(r"data/Forgery_Dataset/train_labels.csv", r"data/Forgery_Dataset")
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = ForgeryClassifier().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(5):
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.unsqueeze(1).to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "models/forgery_classifier.pth")