import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import seaborn as sns

def plot_confusion_matrix(y_true, y_pred, classes, save_path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")

def plot_roc_curve(y_true, y_scores, save_path="roc_curve.png"):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    print(f"ROC curve saved to {save_path}")

def validate_model(model, dataloader, device):
    """
    Runs validation and saves plots.
    Assumes binary classification for now (Damaged vs Repaired).
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model.model(images)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy()[:, 1]) # Probability of positive class (Repaired)
            
    # Classification Report
    print(classification_report(all_labels, all_preds, target_names=["Damaged", "Repaired"]))
    
    # Plots
    plot_confusion_matrix(all_labels, all_preds, classes=["Damaged", "Repaired"], save_path="ml/confusion_matrix.png")
    plot_roc_curve(all_labels, all_probs, save_path="ml/roc_curve.png")

if __name__ == "__main__":
    print("Validation script ready throughout. Import `validate_model` to use in `train.py`.")
