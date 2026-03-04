"""
Architecture du modèle FashionClassifier
"""
import torch
import torch.nn as nn
from torchvision import models


class FashionClassifier(nn.Module):
    """
    Modèle de classification de vêtements
    Architecture identique à celle utilisée pendant l'entraînement
    """
    
    def __init__(self, num_classes: int = 54):
        super(FashionClassifier, self).__init__()
        
        # EfficientNet-B0 pré-entraîné (architecture identique au training)
        self.backbone = models.efficientnet_b0(weights=None)
        
        # Récupère le nombre de features en entrée du classifier
        in_features = self.backbone.classifier[1].in_features
        
        # Remplace le classifier par Identity
        self.backbone.classifier = nn.Identity()
        
        # Head de classification (identique au training)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x
