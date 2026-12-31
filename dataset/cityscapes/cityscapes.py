import os
import cv2
import numpy as np

from dataset.dataset import BaseDataset

from utils.utils import print_colored

from .labels import labels

# DEPTH CONFIG (Cityscapes specific)
DEPTH_BIT = 16
DEPTH_MIN = 0.0
DEPTH_MAX = 300.0
DEPTH_RANGE = DEPTH_MAX - DEPTH_MIN
DEPTH_SCALE = (2**DEPTH_BIT - 1) / DEPTH_RANGE

class Cityscapes(BaseDataset):
    def __init__(
            self, 
            data_path,
            split,
            filenames_path='./dataset/cityscapes/',
            label_map='trainId', 
            crop_size=(518, 518),
            dmin=1e-3,
            dmax=80.0,
            num_classes=20,
            ignore_index=19,
            ignore_value_normals=255.0,
            random_scale=False,
        ):
        super().__init__(crop_size)
        self.data_path = data_path 
        self.split = split
        self.crop_size = crop_size
        self.dmin = dmin
        self.dmax = dmax
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ignore_value_normals = ignore_value_normals
        if label_map not in ['trainId']:
            print_colored(f'Unsupported label_map {label_map}', 'bright_yellow')
            raise ValueError(f'Unsupported label_map {label_map}')
        # label mappings
        self.id_to_trainId_map = np.ones(256, dtype=np.uint8) * 19
        for lbl in labels:
            if lbl.id >= 0 and lbl.id < 256:
                self.id_to_trainId_map[lbl.id] = lbl.trainId
        # read file list
        if self.split == 'train':
            txt_file = 'cityscapes_train.txt'
        elif self.split == 'val':
            txt_file = 'cityscapes_val.txt'
        elif self.split == "test":
            txt_file = 'cityscapes_test.txt'
        else:
            print_colored(f'Unknown split: {self.split}', 'bright_red')
            raise ValueError(f'Unknown split: {self.split}')
        self.filenames_list = self.readTXT(os.path.join(filenames_path, txt_file))

    def __len__(self):
        return len(self.filenames_list)

    def __getitem__(self, idx):
        # Get paths
        line_splits = self.filenames_list[idx].split(' ')
        img_path   = os.path.join(self.data_path, line_splits[0])
        seg_path   = os.path.join(self.data_path, line_splits[1])
        depth_path = os.path.join(self.data_path, line_splits[2])
        # Get filename
        filename = depth_path.split(os.sep)[-1]
        filename = filename.replace("_depth.png", "")
        # Load data
        # - image: BGR -> RGB
        image = cv2.imread(img_path)
        if image is None:
            print_colored(f'Failed to load image: {img_path}', 'bright_red')
            raise FileNotFoundError(f'Failed to load image')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # - depth: 16-bit encoding, log scale preprocessing
        depth_uint16 = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        depth = depth_uint16.astype(np.float32) / DEPTH_SCALE + DEPTH_MIN
        depth = np.log(depth.clip(self.dmin, self.dmax) / self.dmin) / np.log(self.dmax / self.dmin)
        # - seg: 8-bit encoding (trainId)
        seg_original = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
        seg = self.id_to_trainId_map[seg_original]
        # - boundary: canny & dilation from seg
        boundary = self.generate_boundary(seg, edge_size=4)
        # Augmentation
        image, depth, seg, boundary = self.augment_data(image, depth, seg, boundary, split=self.split)
        return {'image': image, 'depth': depth, 'seg': seg, 'boundary': boundary, 'filename' : filename}
