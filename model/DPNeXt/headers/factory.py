from .seg import SemanticSegmentationHead
from .depth import AbsoluteDepthHead
from .boundary import BoundaryHead
from .norm import SurfaceNormalHead

from utils.utils import print_colored

def create_header(task, in_channels, **kwargs):
    """
    Args:
        task (str): Task name (e.g., semantic_segmentation, depth, boundary)
        in_channels (int): Input feature channels
        **kwargs: Task-specific arguments (e.g., num_classes for semantic segmentation)
    """
    task = task.lower()
    if task == 'semantic_segmentation':
        assert 'num_classes' in kwargs, "SemanticSegmentationHead requires 'num_classes' argument"
        return SemanticSegmentationHead(in_channels, **kwargs)
    elif task == 'depth':
        return AbsoluteDepthHead(in_channels)
    elif task == 'boundary':
        return BoundaryHead(in_channels)
    elif task == 'normals':
        return SurfaceNormalHead(in_channels)
    else:
        print_colored(f'Header task {task} is not supported', 'bright_red')
        raise ValueError(f'Header task {task} is not supported')