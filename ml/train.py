import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import cv2
import os
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

# Import models
from models.repair_classifier import RepairClassifier
from models.siamese_model import SiameseNetwork

# Data Augmentation for Indian Roads
def get_train_transforms():
    return A.Compose([
        A.Resize(300, 300),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        # Indian Road Conditions
        A.RandomBrightnessContrast(p=0.5), # Sun/Shadow
        A.MotionBlur(blur_limit=7, p=0.2), # Motion
        # A.GaussNoise(var_limit=(10.0, 50.0), p=0.2), # Removed due to version conflict
        # A.Rain(p=0.1), # Removed: Rain augmentation not found in this version
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def get_valid_transforms():
    return A.Compose([
        A.Resize(300, 300),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

class RoadDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, torch.tensor(label, dtype=torch.long)

def train_repair_classifier(train_loader, val_loader, epochs=10):
    model = RepairClassifier(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model.model(images) # Access underlying EfficientNet
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}")
        
        # Validation
        validate_repair_classifier(model, val_loader, device)

    # Save model
    import os
    save_path = os.path.abspath("repair_classifier.pth")
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

def validate_repair_classifier(model, val_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model.model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # Metrics
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:\n", cm)
    
    # ROC Curve would need probabilities, not hard preds
    # ...

if __name__ == "__main__":
    import glob
    import os

    # Define paths
    TRAIN_DIR = "data/train"
    VAL_DIR = "data/val"
    
    # helper to load paths and labels
    def load_data_from_folder(root_dir):
        image_paths = []
        labels = []
        
        # Class 0: Damaged (Potholes), Class 1: Repaired (Patches/Good)
        classes = {'damaged': 0, 'repaired': 1}
        
        for class_name, label in classes.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Directory not found: {class_dir}")
                continue
                
            # Grab all images
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.webp', '*.WEBP']:
                files = glob.glob(os.path.join(class_dir, ext))
                image_paths.extend(files)
                labels.extend([label] * len(files))
                
        return image_paths, labels

    print("Loading training data...")
    train_files, train_labels = load_data_from_folder(TRAIN_DIR)
    print(f"Found {len(train_files)} training images.")
    
    print("Loading validation data...")
    val_files, val_labels = load_data_from_folder(VAL_DIR)
    print(f"Found {len(val_files)} validation images.")
    
    # Auto-split if validation is empty but we have training data
    if len(train_files) > 0 and len(val_files) == 0:
        print("No validation data found in 'data/val'.")
        print("Automatically splitting training data (80% Train / 20% Val)...")
        import random
        
        # Combine and shuffle
        combined = list(zip(train_files, train_labels))
        random.shuffle(combined)
        
        # Split point
        split_idx = int(0.8 * len(combined))
        train_part = combined[:split_idx]
        val_part = combined[split_idx:]
        
        # Unzip back into lists
        train_files, train_labels = zip(*train_part) if train_part else ([], [])
        val_files, val_labels = zip(*val_part) if val_part else ([], [])
        
        print(f"New Split: {len(train_files)} Training, {len(val_files)} Validation.")

    if len(train_files) > 0 and len(val_files) > 0:
        # Create Datasets
        train_dataset = RoadDataset(train_files, train_labels, transform=get_train_transforms())
        val_dataset = RoadDataset(val_files, val_labels, transform=get_valid_transforms())
        
        # Create Loaders
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0) # Reduced batch size for safety
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
        
        # Start Training
        train_repair_classifier(train_loader, val_loader, epochs=10)
    else:
        print("Error: Not enough data to Start training.")
        print("Please ensure you have 'data/train/damaged' and 'data/train/repaired' directories with images.")
