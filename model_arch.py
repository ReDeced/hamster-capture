import torch.nn as nn
from torchvision import models
import config

class EmotionClassifier13(nn.Module):
    def __init__(self, num_classes=None, hidden_dim=None, num_layers=None, dropout=None):
        super().__init__()
        
        # Берём из config.py по умолчанию, но можно переопределить при вызове
        self.num_classes = num_classes or config.NUM_CLASSES
        self.hidden_dim = hidden_dim or config.CLASSIFIER_HIDDEN
        self.num_layers = num_layers or config.NUM_HIDDEN_LAYERS
        self.dropout = dropout or config.DROPOUT
        
        self.backbone = models.resnet50(weights=None)
        in_features = self.backbone.fc.in_features
        
        layers = []
        current_dim = in_features
        for i in range(self.num_layers):
            layers.append(nn.Linear(current_dim, self.hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.dropout))
            current_dim = self.hidden_dim
        
        layers.append(nn.Linear(current_dim, self.num_classes))
        self.backbone.fc = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.backbone(x)

    def set_frozen_layers(self, freeze_until=None):
        if freeze_until is None:
            freeze_until = config.FREEZE_UNTIL
            
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        params_list = list(self.backbone.parameters())
        if freeze_until < 0:
            for param in params_list[freeze_until:]:
                param.requires_grad = True
        elif freeze_until == 0:
            for param in self.backbone.parameters():
                param.requires_grad = True
