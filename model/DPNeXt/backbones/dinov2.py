import torch
import torch.nn as nn

from utils.utils import NestedDict

from utils.utils import print_colored

class DINOv2Wrapper(nn.Module):
    def __init__(self, model_name, pretrained=True, out_indices=None, freeze=True):
        super().__init__()
        self.name = model_name
        # Load from Hub
        self.model = torch.hub.load('facebookresearch/dinov2', model_name, pretrained=pretrained)
        # Basic Info
        self.total_blocks = len(self.model.blocks)
        self.embed_dim = self.model.embed_dim
        self.patch_size = self.model.patch_size
        # Layer Selection Logic
        if out_indices is not None:
            self.out_indices = out_indices
        else:
            self.out_indices = self._get_default_indices(self.total_blocks)
        # Safety Check
        if max(self.out_indices) >= self.total_blocks:
            print_colored(
                f'[Error] Requested layer index {max(self.out_indices)} exceeds model depth {self.total_blocks}', 
                'bright_red'
            )
            raise ValueError('Requested layer index exceeds model depth')
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        # Store Feature Info
        self.feature_info = NestedDict({
            'out_indices': self.out_indices,
            'channels': [self.embed_dim] * len(self.out_indices),
            'embed_dim': self.embed_dim,
            'patch_size': self.patch_size,
            'total_blocks': self.total_blocks,
        })

    def _get_default_indices(self, depth):
        """ Returns optimal indices for dense prediction based on depth """
        if depth == 12:   # ViT-Small / ViT-Base
            return [2, 5, 8, 11]
        elif depth == 24: # ViT-Large
            return [5, 11, 17, 23]
        elif depth == 40: # ViT-Giant
            return [9, 19, 29, 39]
        else:
            interval = depth // 4
            return [interval * (i+1) - 1 for i in range(4)]
    
    def get_feature_info(self):
        return self.feature_info

    def forward(self, x):
        # Extract specific layers
        # reshape=True: (B, H*W, C) → (B, C, H, W)
        return self.model.get_intermediate_layers(x, n=self.out_indices, reshape=True)