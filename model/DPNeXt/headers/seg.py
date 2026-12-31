import torch
import torch.nn as nn

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

class SemanticSegmentationHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        mid_channels = in_channels // 2
        
        # Multi-scale feature extraction
        self.aspp1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(True)
        )
        self.aspp2 = ASPPConv(in_channels, mid_channels, dilation=6)
        self.aspp3 = ASPPConv(in_channels, mid_channels, dilation=12)
        self.aspp4 = ASPPConv(in_channels, mid_channels, dilation=18)
        
        # Feature aggregation and classification
        self.project = nn.Sequential(
            nn.Conv2d(mid_channels * 4, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(True),
            nn.Dropout(0.1)
        )
        self.classifier = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        
        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.project(x)
        x = self.classifier(x)
        return x