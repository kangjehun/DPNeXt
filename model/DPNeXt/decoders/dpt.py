import torch.nn as nn
import torch.nn.functional as F

class ResidualConvUnit(nn.Module):
    def __init__(self, features, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(features) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(features) if use_bn else nn.Identity()
        self.activation = nn.ReLU(False)

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        if self.use_bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.use_bn:
            out = self.bn2(out)
        return out + x

class FeatureFusionBlock(nn.Module):
    def __init__(self, fusion_dim):
        super().__init__()
        self.unit1 = ResidualConvUnit(fusion_dim)
        self.unit2 = ResidualConvUnit(fusion_dim)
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

class DPT(nn.Module):
    """ DPT Decoder adapted from DINO-Foresight (NeurIPS 2025). """
    def __init__(
            self,
            feature_info, 
            backbone_name,
            fusion_dim,
            intermediate_dims=[256, 512, 1024, 1024]
        ):
        super().__init__()
        feat_dims = feature_info.channels
        # Constraint Check
        assert len(feat_dims) == 4, f'Expected 4 feature maps, but got {len(feat_dims)}'
        # Projection Layers
        self.projections = nn.ModuleList([
            nn.Conv2d(in_dim, out_dim, kernel_size=1) 
            for in_dim, out_dim in zip(feat_dims, intermediate_dims)
        ])
        # Resize Layers
        self.resize_layers = self._make_resize_layers(backbone_name, intermediate_dims)
        # Reassemble Layers
        self.reassemble_layers = nn.ModuleList([
            nn.Conv2d(in_dim, fusion_dim, kernel_size=3, stride=1, padding=1, bias=False)
            for in_dim in intermediate_dims
        ])
        # RefineNets
        self.refinenet4 = FeatureFusionBlock(fusion_dim)
        self.refinenet3 = FeatureFusionBlock(fusion_dim)
        self.refinenet2 = FeatureFusionBlock(fusion_dim)
        self.refinenet1 = FeatureFusionBlock(fusion_dim)

    def _make_resize_layers(self, name, dims):
        if 'dino' in name:
            return nn.ModuleList([
                nn.ConvTranspose2d(dims[0], dims[0], kernel_size=4, stride=4),
                nn.ConvTranspose2d(dims[1], dims[1], kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(dims[3], dims[3], kernel_size=3, stride=2, padding=1)
            ])
        else:
            raise NotImplementedError(f'Resize layers for {name} not implemented')

    def forward(self, features):
        assert len(features) == 4, f'Expected 4 feature maps, but got {len(features)}'
        prepared_feats = []
        for i, feat in enumerate(features):
            x = self.projections[i](feat)
            x = self.resize_layers[i](x)
            x = self.reassemble_layers[i](x)
            prepared_feats.append(x)
        l1, l2, l3, l4 = prepared_feats
        path4 = self.refinenet4(l4)
        path3 = self.refinenet3(path4, l3)
        path2 = self.refinenet2(path3, l2)
        path1 = self.refinenet1(path2, l1)
        return path1