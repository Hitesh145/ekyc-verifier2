import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseNetwork(nn.Module):
    def __init__(self, embedding_model):
        super().__init__()
        self.embedding = embedding_model  # Shared weights

    def forward(self, img1, img2):
        emb1 = self.embedding(img1)
        emb2 = self.embedding(img2)
        distance = F.pairwise_distance(emb1, emb2)
        match_score = torch.exp(-distance)  # Convert to similarity score
        return match_score