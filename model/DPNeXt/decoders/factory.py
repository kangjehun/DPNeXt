# from .basic import IdentityDecoder, DeconvDecoder
from .dpt import DPT
from .dpnext import DPNeXt
from utils.utils import print_colored

def create_decoder(name, feature_info, options):
    """
    Args:
        name (str): Decoder name
        feature_info (dict): Feature information from the encoder
        options (NestedDict): Additional options for the decoder
    """
    name = name.lower()
    if 'dpt' in name:
        kwargs = {
            'backbone_name': options.backbone_name,
            'fusion_dim': options.fusion_dim,
            'intermediate_dims': options.intermediate_dims,
        }
        return DPT(feature_info, **kwargs)
    elif 'dpnext' in name:
        kwargs = {
            'backbone_name': options.backbone_name,
            'fusion_dim': options.fusion_dim,
        }
        return DPNeXt(feature_info, **kwargs)
    else:
        print_colored(f'Decoder {name} is not supported', 'bright_red')
        raise ValueError(f'Decoder {name} is not supported')