import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

def load_image(image_path: str, size=(224, 224)) -> torch.Tensor:
    """Loads an image, resizes it, and converts it to a tensor."""
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image).unsqueeze(0)

def preprocess_image(image: Image.Image, size=(224, 224)) -> torch.Tensor:
    """Preprocesses a PIL image for model inference."""
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image).unsqueeze(0)
