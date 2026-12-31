# Reference: TaskPrompter (ICLR 2023)
# https://github.com/prismformore/Multi-Task-Transformer.git
import numpy as np

def uint82bin(n, count=8):
    """ returns the binary of integer n, count refers to amount of bits """
    return ''.join([str((n >> y) & 1) for y in range(count-1, -1, -1)])

def labelcolormap(N):
    cmap = np.zeros((N, 3), dtype=np.uint8)
    for i in range(N):
        r = 0
        g = 0
        b = 0
        id = i
        for j in range(7):
            str_id = uint82bin(id)
            r = r ^ (np.uint8(str_id[-1]) << (7-j)) 
            g = g ^ (np.uint8(str_id[-2]) << (7-j))
            b = b ^ (np.uint8(str_id[-3]) << (7-j))
            id = id >> 3
        cmap[i, 0] = r
        cmap[i, 1] = g
        cmap[i, 2] = b
    return cmap

# NYUv2 40-class (plus 1 unknown class)
nyuv2_classes = [
    # 'Unknown', # original id = 0, remap to ignore_index 255
    'wall', 'floor', 'cabinet', 'bed', 'chair',
    'sofa', 'table', 'door', 'window', 'bookshelf',
    'picture', 'counter', 'blinds', 'desk', 'shelves',
    'curtain', 'dresser', 'pillow', 'mirror', 'floor mat',
    'clothes', 'ceiling', 'books', 'refridgerator', 'television',
    'paper', 'towel', 'shower curtain', 'box', 'whiteboard',
    'person', 'night stand', 'toilet', 'sink', 'lamp',
    'bathtub', 'bag', 'otherstructure', 'otherfurniture', 'otherprop'
]
nyuv2_colors = labelcolormap(41)[1:]
trainID2color = {i: tuple(color) for i, color in enumerate(nyuv2_colors)}
trainID2color[255] = (0, 0, 0) # ignore_index color (black)