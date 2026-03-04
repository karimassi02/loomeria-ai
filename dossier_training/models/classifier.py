import torch
import torch.nn as nn
from torchvision import models

class FashionClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # EfficientNet-B0 pré-entraîné, modifiable pour ResNet
        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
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