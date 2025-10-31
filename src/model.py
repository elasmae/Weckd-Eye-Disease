import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

class AttentionResNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = resnet18(weights='DEFAULT')
        self.backbone.fc = nn.Identity()
        self.att_fc = nn.Linear(512, 1)
        self.fc1 = nn.Linear(512, 1024)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        B, C = features.shape
        features = features.unsqueeze(-1).unsqueeze(-1)
        a = torch.sigmoid(self.att_fc(features.view(B, -1, C))).squeeze(-1)
        f_att = features * a.view(B, 1, 1, 1)
        f_gap = f_att.mean(dim=(2, 3))
        x = F.relu(self.fc1(f_gap))
        x = self.dropout(x)
        return self.fc2(x)
