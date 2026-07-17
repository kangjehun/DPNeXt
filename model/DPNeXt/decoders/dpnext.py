import torch.nn as nn
import torch.nn.functional as F

class DDSIConvUnit(nn.Module):
    """ Dual Depthwise Separable Inverted Convolution Unit """
    def __init__(self, fusion_dim):
        super().__init__()
        hidden_dim = int(fusion_dim * 2)
        self.act1 = nn.ReLU(inplace=False)
        self.act = nn.ReLU(True)
        self.dw1 = nn.Conv2d(fusion_dim, fusion_dim, 3, padding=1, groups=fusion_dim, bias=False)
        self.pw1 = nn.Conv2d(fusion_dim, hidden_dim, 1, bias=True)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.dw2 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim, bias=False)
        self.pw2 = nn.Conv2d(hidden_dim, fusion_dim, 1, bias=True)
        self.bn2 = nn.BatchNorm2d(fusion_dim)

    def forward(self, x):
        out = self.act1(x)
        out = self.dw1(out)
        out = self.act(out)
        out = self.pw1(out)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.dw2(out)
        out = self.act(out)
        out = self.pw2(out)
        out = self.bn2(out)
        return out + x

class DDSIFBlock(nn.Module):
    """ Dual Depthwise Separable Inverted Fusion Block """
    def __init__(self, fusion_dim):
        super().__init__()
        self.unit1 = DDSIConvUnit(fusion_dim)
        self.unit2 = DDSIConvUnit(fusion_dim)
        self.out_conv = nn.Conv2d(fusion_dim, fusion_dim, kernel_size=1, bias=True)

    def forward(self, *xs):
        coarse_x = xs[0]
        if len(xs) == 2:
            fine_x = xs[1]
            res = self.unit1(fine_x)
            if coarse_x.shape[-2:] != res.shape[-2:]:
                coarse_x = F.interpolate(coarse_x, size=res.shape[-2:], mode='bilinear', align_corners=True)
            coarse_x = coarse_x + res
        output = self.unit2(coarse_x)
        output = F.interpolate(output, scale_factor=2, mode='bilinear', align_corners=True)
        output = self.out_conv(output)
        return output

class DPNeXt(nn.Module):
    def __init__(
            self, 
            feature_info,
            backbone_name='dinov2_vits14_reg',
            fusion_dim=256,
        ):
        super().__init__()
        feat_dims = feature_info.channels
        # Constraint Check
        assert len(feat_dims) == 4, f'Expected 4 feature maps, but got {len(feat_dims)}'
        # Projection Layers
        self.projections = nn.ModuleList([
            nn.Conv2d(dim, fusion_dim, kernel_size=1) for dim in feat_dims
        ]) # (B, dim, H, W) → (B, fusion_dim, H, W)
        # Resize Layers
        self.resize_layers = self._make_resize_layers(backbone_name, fusion_dim)
        # RefineNets (Feature Fusion Blocks)
        FeatureFusionBlock = DDSIFBlock
        self.refinenet4 = FeatureFusionBlock(fusion_dim)
        self.refinenet3 = FeatureFusionBlock(fusion_dim)
        self.refinenet2 = FeatureFusionBlock(fusion_dim)
        self.refinenet1 = FeatureFusionBlock(fusion_dim)

    def _make_resize_layers(self, name, fusion_dim):
        if 'dino' in name:
            return nn.ModuleList([
                nn.ConvTranspose2d(fusion_dim, fusion_dim, kernel_size=4, stride=4),   # L1: 1/14 → 1/3.5  (4x up)
                nn.ConvTranspose2d(fusion_dim, fusion_dim, kernel_size=2, stride=2),   # L2: 1/14 → 1/7    (2x up)
                nn.Identity(),                                                         # L3: 1/14          (1x)
                nn.Conv2d(fusion_dim, fusion_dim, kernel_size=3, stride=2, padding=1), # L4: 1/14 → 1/28   (2x down)
            ])
        else:
            raise NotImplementedError(f'Resize layers for {name} not implemented')

    def forward(self, features):
        assert len(features) == 4, f'Expected 4 feature maps, but got {len(features)}'
        projections = [
            self.resize_layers[i](self.projections[i](feat))
            for i, feat in enumerate(features)
        ]
        l1, l2, l3, l4 = projections
        path4 = self.refinenet4(l4)
        path3 = self.refinenet3(path4, l3)
        path2 = self.refinenet2(path3, l2)
        path1 = self.refinenet1(path2, l1)
        return path1
