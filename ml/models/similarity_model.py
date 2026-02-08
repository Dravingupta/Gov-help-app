import torch
import torch.nn as nn
from skimage.metrics import structural_similarity as ssim
import numpy as np
from PIL import Image

class SimilarityChecker:
    def __init__(self):
        # We can use a pretrained model for embeddings if needed, 
        # but here we focus on the comparison logic.
        # The user mentioned ResNet50 for embeddings in the prompt, 
        # so we might want to include that if not covered by the Siamese network.
        # But for 'similarity_model.py', the prompt asked for "SSIM + Cosine".
        pass

    def compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Computes Structural Similarity Index (SSIM) between two images.
        Images should be numpy arrays (H, W, C) or (H, W).
        """
        # Ensure images are the same size
        if img1.shape != img2.shape:
            # Resize img2 to match img1
            img2 = np.array(Image.fromarray(img2).resize((img1.shape[1], img1.shape[0])))
        
        # Convert to grayscale for SSIM if needed, or compute per channel and average
        # minimal_ssim requires at least 7x7 image
        
        # Check if color or grayscale
        multichannel = len(img1.shape) > 2
        
        score, _ = ssim(img1, img2, full=True, channel_axis=-1 if multichannel else None, data_range=255)
        return score

    def compute_cosine(self, emb1: torch.Tensor, emb2: torch.Tensor) -> float:
        """
        Computes Cosine Similarity between two embeddings.
        """
        cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        output = cos(emb1, emb2)
        return output.item()
