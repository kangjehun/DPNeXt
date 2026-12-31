import torch.nn as nn

class BoundaryHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        mid_channels = in_channels // 2
        
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(mid_channels // 2, 1, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, x):
        return self.head(x)