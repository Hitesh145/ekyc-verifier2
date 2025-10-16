import torch
import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision.transforms import ToTensor, Normalize, Resize, Compose
from PIL import Image

def generate_gradcam(model, input_image_path, target_layer, device='cuda'):
    """
    Generates Grad-CAM heatmap for a given image and model.
    """
    transform = Compose([
        Resize((224, 224)),
        ToTensor(),
        Normalize([0.5]*3, [0.5]*3)
    ])
    
    img = Image.open(input_image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)

    cam = GradCAM(model=model, target_layers=[target_layer], use_cuda=(device=='cuda'))
    grayscale_cam = cam(input_tensor)[0]

    rgb_img = np.array(img) / 255.0
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    
    return visualization  # numpy array