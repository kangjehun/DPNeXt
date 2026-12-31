import torch.nn as nn

class AbsoluteDepthHead(nn.Module):
    """ Progressive refinement depth head """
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
            
            nn.Conv2d(mid_channels // 2, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.head(x)

class AbsoluteDepthHeadLegacy(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        mid_channels = in_channels // 2        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(True)
        )
        self.tail = nn.Sequential(
            nn.Conv2d(mid_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
    def forward(self, x):
        x = self.conv1(x)
        x = self.tail(x)
        return x