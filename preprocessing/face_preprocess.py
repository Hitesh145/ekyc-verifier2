import torch
from facenet_pytorch import MTCNN
import cv2
from PIL import Image
import numpy as np
import os

# Initialize MTCNN for face detection and alignment
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(image_size=224, margin=20, post_process=True, device=device)

def preprocess_face(img):
    """
    Accepts a PIL Image object and returns a normalized face tensor.
    """
    face_tensor = mtcnn(img)
    if face_tensor is None:
        print("No face detected")
        return None
    return face_tensor


def batch_preprocess(folder_path, output_folder):
    """
    Preprocess all images in a folder and save aligned faces.
    """
    os.makedirs(output_folder, exist_ok=True)
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(folder_path, filename)
            face = preprocess_face(path)
            if face is not None:
                save_path = os.path.join(output_folder, filename)
                save_tensor_as_image(face, save_path)

def save_tensor_as_image(tensor, path):
    """
    Converts a tensor to image and saves it.
    """
    img = tensor.permute(1, 2, 0).numpy() * 255
    img = img.astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))