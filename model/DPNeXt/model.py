import torch
import torch.nn as nn
import torch.nn.functional as F

from model.DPNeXt.backbones.factory import create_backbone
from model.DPNeXt.decoders.factory import create_decoder
from model.DPNeXt.headers.factory import create_header

from utils.utils import NestedDict

class DPNeXt(nn.Module):
    def __init__(self, args, d_min, d_max, num_classes):
        super().__init__()
        self.dataset = args.dataset
        self.d_min = d_min
        self.d_max = d_max
        # Backbone
        self.encoder = create_backbone(args.backbone, pretrained=True, out_indices=args.out_indices, freeze=args.freeze_backbone)
        self.feature_info = self.encoder.get_feature_info()
        self.patch_size = self.feature_info.patch_size
        # Decoder
        options = NestedDict({
            'backbone_name': args.backbone,
            'fusion_dim': args.fusion_dim,
            'intermediate_dims': args.intermediate_dims,
        })
        self.decoder = create_decoder(args.decoder, self.feature_info, options)
        # Header
        seg_kwargs = {'num_classes': num_classes}
        self.seg_head = create_header('semantic_segmentation', args.fusion_dim, **seg_kwargs)
        self.depth_head = create_header('depth', args.fusion_dim)
        self.boundary_head = None
        if args.decoder in ['dpnext']:
            self.boundary_head = create_header('boundary', args.fusion_dim)
        if self.dataset.lower() == 'nyuv2':
            self.norm_head = create_header('normals', args.fusion_dim)
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        # Initialize Decoder
        for m in self.decoder.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        # Initialize Heads
        heads = [self.seg_head, self.depth_head]
        if self.boundary_head is not None:
            heads.append(self.boundary_head)
        if self.dataset.lower() == 'nyuv2':
            heads.append(self.norm_head)
        for head in heads:
            last_layer = None
            for m in head.modules():
                if isinstance(m, nn.Conv2d): last_layer = m
            for m in head.modules():
                if isinstance(m, nn.Conv2d):
                    if m is last_layer:
                        # Final projection: Normal init (std=0.001)
                        nn.init.normal_(m.weight, std=0.001)
                        if m.bias is not None: nn.init.constant_(m.bias, 0)
                    else:
                        # Intermediate layers: Kaiming Normal
                        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                        if m.bias is not None: nn.init.constant_(m.bias, 0)
                elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                    
    def forward(self, x):
        """
        Args:
            x (Tensor): Input image tensor (B, C, H, W)
            d_min (float): Minimum depth value for scaling
            d_max (float): Maximum depth value for scaling
        """
        _, _, H, W = x.shape
        d_min, d_max = self.d_min, self.d_max
        # Padding
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        # Encoder
        features = self.encoder(x)
        # Decoder
        feat = self.decoder(features)
        # Heads
        out = {}
        H_pad, W_pad = x.shape[2], x.shape[3]
        # boundary
        if self.boundary_head is not None:
            pred_b = self.boundary_head(feat)
            out['boundary'] = self._post_process(pred_b, H_pad, W_pad, pad_h, pad_w)
        # semantic segmentation
        pred_s = self.seg_head(feat)
        out['semantic_segmentation'] = self._post_process(pred_s, H_pad, W_pad, pad_h, pad_w)
        # depth
        pred_d = self.depth_head(feat)
        d = self._post_process(pred_d, H_pad, W_pad, pad_h, pad_w)
        d = torch.sigmoid(d)
        # Log-Norm Scale
        scale = torch.log(torch.tensor(d_max / d_min, device=d.device))
        d = d_min * torch.exp(scale * d)
        out['depth'] = d
        # surface normals (opional)
        if self.dataset.lower() == 'nyuv2':
            pred_n = self.norm_head(feat)
            pred_n = self._post_process(pred_n, H_pad, W_pad, pad_h, pad_w)
            norm = torch.norm(pred_n, p=2, dim=1, keepdim=True)
            out['normals'] = pred_n / (norm + 1e-12)
        return out

    def _post_process(self, x, H_pad, W_pad, pad_h, pad_w):
        x = F.interpolate(x, (H_pad, W_pad), mode='bilinear', align_corners=False)
        if pad_h > 0 or pad_w > 0:
            H_orig = H_pad - pad_h
            W_orig = W_pad - pad_w
            x = x[:, :, :H_orig, :W_orig]
        return x
