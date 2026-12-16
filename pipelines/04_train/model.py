"""MobileNetV3-Large with an exact, closed-form Grad-CAM exported inside the graph."""
import timm
import torch
from torch import nn
from torch.nn import functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class LeafNet(nn.Module):
    def __init__(self, n_classes: int, weights: str | None = None):
        super().__init__()
        net = timm.create_model("mobilenetv3_large_100", pretrained=False)
        if weights:
            net.load_state_dict(torch.load(weights, map_location="cpu"))
        net.classifier = nn.Linear(net.classifier.in_features, n_classes)
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def features(self, x):
        return self.net.forward_features((x - self.mean) / self.std)

    def head(self, fmap):
        n = self.net
        pooled = fmap.mean((2, 3), keepdim=True)
        z = n.conv_head(pooled).flatten(1)
        return z, n.classifier(F.hardswish(z))

    def forward(self, x):
        """Returns logits (N, C) and the Grad-CAM map (N, 7, 7) of the top class.

        Everything after the last feature map is pool -> linear -> hardswish -> linear,
        so d(logit_c)/d(pooled) = W1' (W2[c] * hardswish'(z)) needs no autograd.
        """
        fmap = self.features(x)
        z, logits = self.head(fmap)
        top = logits.argmax(1)
        # hardswish': 0 below -3, 1 above 3, (2z+3)/6 between (which ranges -0.5..1.5, so no clamping).
        dh = torch.where(z > 3, torch.ones_like(z), torch.where(z < -3, torch.zeros_like(z), (2 * z + 3) / 6))
        grad = (self.net.classifier.weight[top] * dh) @ self.net.conv_head.weight.flatten(1)
        cam = F.relu((grad[:, :, None, None] * fmap).sum(1))
        return logits, cam
