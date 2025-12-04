import torch
import torch.nn as nn

class FusionModel(nn.Module):
    def __init__(self, visual_dim=1280, text_dim=768, hidden_dim=512, num_classes=3):
        super(FusionModel, self).__init__()

        self.fc_visual = nn.Linear(visual_dim, hidden_dim)
        self.fc_text = nn.Linear(text_dim, hidden_dim)

        self.relu = nn.ReLU()

        # final fusion layer
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, visual_feat, text_feat):
        v = self.relu(self.fc_visual(visual_feat))
        t = self.relu(self.fc_text(text_feat))

        combined = torch.cat((v, t), dim=1)
        output = self.classifier(combined)
        return output
