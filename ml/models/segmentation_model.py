import torch
import segmentation_models_pytorch as smp
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

class RoadSegmenter:
    def __init__(self, encoder_name="mobilenet_v2", encoder_weights="imagenet"):
        # Switched to MobileNetV2 (lightweight ~10MB)
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name, 
            encoder_weights=encoder_weights, 
            in_channels=3, 
            classes=1, 
            activation="sigmoid"
        )
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def predict(self, image: Image.Image) -> np.ndarray:
        """
        Returns a binary mask of the road.
        """
        # Preprocess
        original_size = image.size
        # MobileNet specific preprocessing if needed, usually mostly standard
        transform = transforms.Compose([
            transforms.Resize((256, 256)), # Resize for model input (multiple of 32)
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        input_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            
        mask = output.squeeze().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8) # Thresholding
        
        # Resize mask back to original size
        mask_img = Image.fromarray(mask * 255).resize(original_size, resample=Image.NEAREST)
        return np.array(mask_img) // 255

    def get_road_crop(self, image: Image.Image) -> Image.Image:
        """
        Returns the image cropped/masked to only show road.
        """
        mask = self.predict(image)
        
        # Check if mask is mostly empty (e.g. < 1% road detected)
        if np.sum(mask) < (mask.size * 0.01):
            print("Warning: No road detected in segmentation. Using full image.")
            return image
            
        image_np = np.array(image)
        
        # Apply mask
        road_only = image_np * mask[:, :, np.newaxis]
        
        # Return as PIL Image
        return Image.fromarray(road_only)
