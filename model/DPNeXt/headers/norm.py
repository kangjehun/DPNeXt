import torch.nn as nn

class SurfaceNormalHead(nn.Module):
    """ Normal estimation head with progressive refinement """
    def __init__(self, in_channels):
        super().__init__()
        mid_channels = in_channels // 2
        
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(True),
            
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(True),
            
            nn.Conv2d(mid_channels // 2, 3, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, x):
        return self.head(x)