import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3
import torchvision.transforms as transforms
from PIL import Image

class RepairClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(RepairClassifier, self).__init__()
        self.model = efficientnet_b3(pretrained=pretrained)
        
        # Replace the classifier head
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device)
        
        # Check for trained weights
        import os
        # Current file is in ml/models/repair_classifier.py
        # Weights are in ml/repair_classifier.pth (one level up)
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        weights_path = os.path.join(base_dir, "repair_classifier.pth")
        
        print(f"Looking for weights at: {weights_path}")
        
        if os.path.exists(weights_path):
            print(f"Loading trained weights from {weights_path}...")
            try:
                state_dict = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.has_trained_weights = True
                print("Successfully loaded trained weights!")
            except Exception as e:
                print(f"Failed to load weights: {e}")
                self.has_trained_weights = False
        else:
            print("No trained weights found. Using Heuristics mode.")
            self.has_trained_weights = False
            
        self.model.eval()

    def preprocess(self, image: Image.Image):
        transform = transforms.Compose([
            transforms.Resize((300, 300)), # EfficientNet-B3 resolution
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return transform(image).unsqueeze(0).to(self.device)

    def predict(self, image: Image.Image):
        # Debug Model State
        print(f"DEBUG: has_trained_weights={self.has_trained_weights}")
        # Re-check path just in case
        import os
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        check_path = os.path.join(base_dir, "repair_classifier.pth")
        print(f"DEBUG: Checking path again: {check_path}, Exists: {os.path.exists(check_path)}")
        # Lazy load logic
        # We use a new attribute _tried_loading to ensure we try at least once even if has_trained_weights is False
        if not self.has_trained_weights:
            print(f"DEBUG: Weights check - has_trained={self.has_trained_weights}, path={check_path}, exists={os.path.exists(check_path)}")
            if os.path.exists(check_path):
                print(f"DEBUG: Attempting to load weights from {check_path}...")
                try:
                    state_dict = torch.load(check_path, map_location=self.device)
                    self.model.load_state_dict(state_dict)
                    self.has_trained_weights = True
                    print("DEBUG: Lazy load successful!")
                except Exception as e:
                    print(f"DEBUG: Lazy load failed: {e}")
            else:
                 print("DEBUG: Weights file still not found.")

        if self.model is None:
            return 0.5 # Should not happen
        # Hybrid approach: Use model weights + heuristic
        # Since weights are random initially, we'll bias with a heuristic for the demo
        
        # 1. Model Prediction
        input_tensor = self.preprocess(image)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            model_prob = probs.cpu().numpy()[0][1] # Probability of "repaired"
            
        # 2. Heuristic Prediction (Smoothness/Edge Density)
        try:
            # 1. Attempt using Heuristic
            # Repaired roads (patches) are often smoother than potholes
            import cv2
            import numpy as np
            
            img_np = np.array(image)
            if len(img_np.shape) == 3 and img_np.shape[2] == 3:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            else:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if len(img_np.shape) == 3 else img_np

            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.sum(edges) / edges.size
            
            # Relaxed formula
            score_density = max(0, min(1, 1 - (edge_density * 2)))
            mean_brightness = np.mean(gray)
            score_brightness = 0.8 if 20 < mean_brightness < 180 else 0.5
            
            heuristic_prob = (0.6 * score_density) + (0.4 * score_brightness)
            heuristic_prob = max(0.4, heuristic_prob)
            
        except Exception as e:
            print(f"Heuristic failed: {e}")
            heuristic_prob = 0.5

        # 2. Decision: Model vs Heuristic
        # If we have trained weights, trust the model MORE.
        # If model is confident (>0.8 or <0.2), use model.
        # Otherwise, blend with heuristic.
        
        if self.has_trained_weights:
            # Trust model if it's decisive
            if model_prob > 0.8 or model_prob < 0.2:
                return float(model_prob)
            else:
                # Ambiguous case: Blend with heuristic
                return float(0.7 * model_prob + 0.3 * heuristic_prob)
        else:
            # Untrained: Trust heuristic mainly
            return float(heuristic_prob)
