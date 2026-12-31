import timm

import torch.nn as nn

from utils.utils import print_colored

class TimmWrapper(nn.Module):
    def __init__(self, model_name, pretrained=True, out_indices=None):
        super().__init__()
        self.name = model_name
        # Inspection
        try:
            temp_model = timm.create_model(model_name, pretrained=False, num_classes=0)
            self.total_blocks = len(temp_model.blocks)
            del temp_model
        except Exception as e:
            print_colored(f'[Error] Failed to inspect {model_name} from timm', 'bright_red')
            print_colored('Try updating timm (≥ 1.0.20): pip install --upgrade timm', 'yellow')
            raise e
        # Layer Selection
        out_indices = self._get_default_indices(self.total_blocks) if out_indices is None else out_indices
        # Load Model
        try:
            self.model = timm.create_model(
                model_name, 
                pretrained=pretrained, 
                features_only=True,
                out_indices=out_indices,
                dynamic_img_size=True,
            )
        except Exception as e:
            print_colored(f'[Error] Failed to load {model_name} from timm', 'bright_red')
            print_colored('Try updating timm (≥ 1.0.20): pip install --upgrade timm', 'yellow')
            raise e
        # Get Feature Info
        self.channels_list = self.model.feature_info.channels()
        self.patch_size = self.model.feature_info.reduction()[0]
        self.feature_info = {
            'total_blocks': self.total_blocks,
            'patch_size': self.patch_size,
            'embed_dim': self.channels_list[-1],
            'out_indices': out_indices,
            'channels': self.channels_list,
        }
        
    def _get_default_indices(self, depth):
        interval = depth // 4
        return [interval * (i+1) - 1 for i in range(4)]
    
    def get_feature_info(self):
        return self.feature_info
    
    def forward(self, x):
        return self.model(x)