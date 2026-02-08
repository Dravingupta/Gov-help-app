import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

class SiameseNetwork(nn.Module):
    def __init__(self, backbone='efficientnet_b0', pretrained=True):
        super(SiameseNetwork, self).__init__()
        
        # EfficientNet-B0 (lightweight ~20MB)
        self.backbone = efficientnet_b0(pretrained=pretrained)
            
        # Remove the classifier head. EfficientNet features are in .features
        # Depending on implementation, we might need average pooling
        self.feature_extractor = self.backbone.features
        self.avgpool = self.backbone.avgpool
        self.flatten = nn.Flatten()
        
        # EfficientNet-B0 feature dim is 1280
        feature_dim = 1280
        
        # Classifier for the difference
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward_one(self, x):
        x = self.feature_extractor(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return x

    def forward(self, input1, input2):
        # Get embeddings
        emb1 = self.forward_one(input1)
        emb2 = self.forward_one(input2)
        
        # Concatenate embeddings
        combined = torch.cat((emb1, emb2), 1)
        
        prob = self.classifier(combined)
        
        # Euclidean distance
        euclidean_distance = torch.pairwise_distance(emb1, emb2)
        
        return prob, euclidean_distance, emb1, emb2
