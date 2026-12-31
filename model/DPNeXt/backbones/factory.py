from .dinov2 import DINOv2Wrapper
from utils.utils import print_colored

def create_backbone(name, pretrained=True, out_indices=None, freeze=True):
    """
    Args:
        name (str): Model name
        pretrained (bool): Load weights
        freeze (bool): Freeze backbone layers
        out_indices (list, optional): Specific 0-based block indices to extract
    """
    name = name.lower()
    if 'dinov2' in name:
        return DINOv2Wrapper(name, pretrained=pretrained, out_indices=out_indices, freeze=freeze)
    else:
        print_colored(f'Backbone {name} is not supported', 'bright_red')
        raise ValueError(f'Backbone {name} is not supported')