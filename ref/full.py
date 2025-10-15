from torch import nn


class UpgradedMLPFeatureTransformer(nn.Module):
    def __init__(self, in_dim=1024, hidden_dims=[1024, 512, 512], out_dim=256, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList()
        prev_dim = in_dim
        for h_dim in hidden_dims:
            self.layers.append(nn.Linear(prev_dim, h_dim))
            prev_dim = h_dim
        self.output_layer = nn.Linear(prev_dim, out_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        residual = self.residual_proj(x)
        for layer in self.layers:
            x = layer(x)
            x = self.activation(x)
            x = self.dropout(x)
        x = self.output_layer(x)
        x = self.norm(x)
        x = x + residual
        return x

class ClassificationHead(nn.Module):
    def __init__(self, in_dim=256, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)
