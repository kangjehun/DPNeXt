import cv2
import torch

import numpy as np
import albumentations as A
import torchvision.transforms as transforms

from torch.utils.data import Dataset

from utils.utils import print_colored

class BaseDataset(Dataset):
    """
    Abstract Base Class for all datasets
    Handles common augmentations and data reading utilities
    """
    def __init__(self, crop_size):
        # Basic Color Augmentations (RGB only)
        self.basic_transform = [
            A.RandomBrightnessContrast(),
            A.RandomGamma(),
            A.HueSaturationValue()
        ]
        # Physical Augmentations (Geometric)
        self.physical_transform = [
            A.HorizontalFlip(),
            A.RandomCrop(crop_size[0], crop_size[1])
        ]
        # Normalization
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )

    def readTXT(self, txt_path):
        with open(txt_path, 'r') as f:
            listInTXT = [line.strip() for line in f]
        return listInTXT
    
    def generate_boundary(self, mask, edge_size=4):
        edge = cv2.Canny(mask, 0.1, 0.2)
        kernel = np.ones((edge_size, edge_size), np.uint8)
        edge = cv2.dilate(edge, kernel, iterations=1)
        edge = (edge > 50).astype(np.float32)
        return edge

    def augment_data(self, image, depth, seg, boundary=None, split='train'):
        """
        train: Applies Color + Physical(RandomCrop/Flip) augmentations
        val/test: Applies only Normalization & Tensor conversion
        
        Returns:
            image: Tensor (C, H, W), torch.float32, normalized
            depth: Tensor (H, W), torch.float32, normalized, log scale
            seg: Tensor (H, W), torch.long, class indices
            boundary: Tensor (H, W), torch.float32, binary edge map (optional)
        """
        if split == 'train':
            # Color Augmentation (image only)
            aug_color = A.Compose(transforms=self.basic_transform)
            image = aug_color(image=image)['image']
            # Physical Augmentation (spatial sync: image, depth, seg, boundary)
            additional_targets = {'depth': 'image', 'seg': 'mask'}
            data_args = {'image': image, 'depth': depth, 'seg': seg}
            if boundary is not None:
                additional_targets['boundary'] = 'mask'
                data_args['boundary'] = boundary
            aug_physical = A.Compose(transforms=self.physical_transform, additional_targets=additional_targets)
            augmented = aug_physical(**data_args)
            # Unpack
            image = augmented['image']
            depth = augmented['depth']
            seg = augmented['seg']
            if boundary is not None:
                boundary = augmented['boundary']
        # Finalize (Normalization & Tensor Conversion)
        image = self.to_tensor(image)
        image = self.normalize(image)
        depth = torch.from_numpy(depth).float().squeeze()
        seg = torch.from_numpy(seg).long().squeeze()
        if boundary is not None:
            boundary = torch.from_numpy(boundary).float().squeeze()
            return image, depth, seg, boundary
        return image, depth, seg

class DatasetHandler:
    """ Dataset Handler to instantiate specific datasets """
    @staticmethod
    def get_dataset(dataset_name, data_path, split, **kwargs):
        """
        Args:
            dataset_name (str): Name of the dataset (e.g., 'cityscapes', 'nyuv2')
            data_path (str): Path to dataset root
            split (str): 'train', 'val', or 'test'
            **kwargs: Additional arguments for each dataset (e.g., crop_size, augmentations)
        """
        name = dataset_name.lower()
        if name == 'cityscapes':
            from dataset.cityscapes.cityscapes import Cityscapes
            return Cityscapes(data_path, split, **kwargs)
        elif name == 'nyuv2':
            from dataset.nyuv2.nyuv2 import NYUv2
            return NYUv2(data_path, split, **kwargs)
        else:
            print_colored(f'[Error] Dataset {name} is not supported', 'bright_red')
            raise ValueError(f'Dataset {dataset_name} is not supported')