import torch
from facenet_pytorch import InceptionResnetV1

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load pretrained model
embedding_model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def get_embedding(face_tensor):
    """
    Converts a preprocessed face tensor into a 512D embedding.
    Input: face_tensor of shape [3, 224, 224]
    Output: embedding tensor of shape [512]
    """
    if face_tensor.ndim == 3:
        face_tensor = face_tensor.unsqueeze(0)  # Add batch dimension

    face_tensor = face_tensor.to(device)
    with torch.no_grad():
        embedding = embedding_model(face_tensor)
    return embedding.squeeze(0)  # Remove batch dimension