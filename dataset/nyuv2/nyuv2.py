import os
import cv2
import torch
import numpy as np
import albumentations as A

from dataset.dataset import BaseDataset
from utils.utils import print_colored

class NYUv2(BaseDataset):
    def __init__(
            self, 
            data_path,
            split,
            filenames_path='./dataset/nyuv2/',
            crop_size=(448, 576),
            dmin=1e-3,
            dmax=10.0,
            num_classes=40,
            ignore_index=255,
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
        self.random_scale = random_scale
        # NYUv2-specific physical augmentations
        self.nyu_physical_transform = []
        if self.random_scale:
            self.nyu_physical_transform.extend([
                A.RandomScale(scale_limit=(-0.5, 0.5), p=0.5), # x0.5 to x1.5
                A.PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=cv2.BORDER_CONSTANT),
            ])
        self.nyu_physical_transform.append(A.RandomCrop(crop_size[0], crop_size[1]))
        if self.split == 'train':
            txt_file = 'nyuv2_train.txt'
        elif self.split == 'val':
            txt_file = 'nyuv2_val.txt'
        else:
            print_colored(f'[Error] Unknown split: {self.split}', 'bright_red')
            raise ValueError(f'Unknown split: {self.split}')
        self.filenames_list = self.readTXT(os.path.join(filenames_path, txt_file))

    def __len__(self):
        return len(self.filenames_list)

    def augment_nyu_data(self, image, depth, seg, boundary, normals, valid_normal_mask=None, split='train'):
        """ Custom augmentation logic to properly handle Surface Normals """
        if split == 'train':
            # Basic Color Augmentations (RGB only)
            aug_color = A.Compose(transforms=self.basic_transform)
            image = aug_color(image=image)['image']
            # Explicit padding masks (1: valid, 0: padded)
            pad_mask = np.ones(image.shape[:2], dtype=np.float32)
            # Physical Augmentations (Geometric)
            additional_targets = {'depth': 'image', 'seg': 'mask', 'boundary': 'mask', 'normals': 'image', 'pad_mask': 'mask'}
            if self.random_scale and valid_normal_mask is not None:
                additional_targets['valid_normal_mask'] = 'mask'
            aug_physical = A.Compose(transforms=self.nyu_physical_transform, additional_targets=additional_targets)
            if self.random_scale and valid_normal_mask is not None:
                cropped = aug_physical(image=image, depth=depth, seg=seg, boundary=boundary, normals=normals, 
                                       valid_normal_mask=valid_normal_mask, pad_mask=pad_mask)
                valid_normal_mask = cropped['valid_normal_mask']
                pad_mask = cropped['pad_mask']
            else:
                cropped = aug_physical(image=image, depth=depth, seg=seg, boundary=boundary, normals=normals, pad_mask=pad_mask)
                pad_mask = cropped['pad_mask']
            # Unpack augmented data
            image = cropped['image']
            depth = cropped['depth']
            seg = cropped['seg']
            boundary = cropped['boundary']
            normals = cropped['normals']
            # Horizontal Flip (manually implemented to handle normals)
            if np.random.rand() < 0.5:
                image = cv2.flip(image, 1)
                depth = cv2.flip(depth, 1)
                seg = cv2.flip(seg, 1)
                boundary = cv2.flip(boundary, 1)
                normals = cv2.flip(normals, 1)
                pad_mask = cv2.flip(pad_mask, 1)
                normals[:, :, 0] *= -1
                if self.random_scale and valid_normal_mask is not None:
                    valid_normal_mask = cv2.flip(valid_normal_mask, 1) # 1 for horizontal flip
            # Post-processing
            if self.random_scale and valid_normal_mask is not None:
                # Re-normalize valid normals after augmentation
                valid_pixels = valid_normal_mask == 1
                if valid_pixels.any():
                    mags = np.sqrt(normals[valid_pixels, 0]**2 + normals[valid_pixels, 1]**2 + normals[valid_pixels, 2]**2)
                    mags[mags == 0] = 1e-5 # Prevent division by zero
                    normals[valid_pixels, 0] /= mags
                    normals[valid_pixels, 1] /= mags
                    normals[valid_pixels, 2] /= mags
                # Safely restore the ignore value, 0 (invalid) or 255 (pad)
                normals[valid_normal_mask != 1] = self.ignore_value_normals
            # Handle padded regions for seg, depth, boundary, and normals
            # depth: [0.0, 1.0], pad: -1.0
            # seg: [0, num_classes-1], pad: 255.0
            # boundary: [0 or 1], pad: 255.0
            # normals: [-1.0, 1.0], pad: ignore_value_normals (e.g. 255.0)
            # valid_normal_mask: [0 or 1], pad: 0
            if self.random_scale:
                is_padded = (pad_mask == 0)
                seg[is_padded] = 255.0
                depth[is_padded] = -1.0
                boundary[is_padded] = 255.0
                normals[is_padded] = self.ignore_value_normals
        # Finalize (Normalization & Tensor Conversion)
        image = self.to_tensor(image)
        image = self.normalize(image)                                       # (C, H, W), torch.float32, normalized
        depth = torch.from_numpy(depth.copy()).float().squeeze()            # (H, W), torch.float32, normalized, log scale
        seg = torch.from_numpy(seg.copy()).long().squeeze()                 # (H, W), torch.long, class indices
        boundary = torch.from_numpy(boundary.copy()).float().squeeze()      # (H, W), torch.float32, binary edge map
        normals = torch.from_numpy(normals.copy()).float().permute(2, 0, 1) # (C, H, W), torch.float32, normalized
        return image, depth, seg, boundary, normals

    def __getitem__(self, idx):
        # Get filename
        filename = self.filenames_list[idx]
        img_path     = os.path.join(self.data_path, 'images', f'{filename}.jpg')
        depth_path   = os.path.join(self.data_path, 'depth', f'{filename}.npy')
        seg_path     = os.path.join(self.data_path, 'segmentation', f'{filename}.png')
        bound_path   = os.path.join(self.data_path, 'edge', f'{filename}.npy')
        normals_path = os.path.join(self.data_path, 'normals', f'{filename}.npy')
        # Load Data
        # - image: BGR -> RGB
        image = cv2.imread(img_path)
        if image is None:
            print_colored(f'Failed to load image: {img_path}', 'bright_red')
            raise FileNotFoundError(f'Failed to load image')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # - depth: .npy format (float32, meters), log scale preprocessing
        depth_raw = np.load(depth_path).astype(np.float32)
        log_scale = np.log(self.dmax / self.dmin)
        depth = np.log(np.clip(depth_raw, self.dmin, self.dmax) / self.dmin) / log_scale
        # - seg: .png format, uint8, class indices (0-40, where 0 is unknown and mapped to ignore_index 255)
        seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        seg = seg - 1
        seg[seg == -1] = 255
        # - boundary: .npy format, float32, [0.0, 1.0] binary edge map
        boundary = np.load(bound_path).astype(np.float32)
        assert boundary.ndim == 2, f"[Error] Boundary must be 2D, got {boundary.ndim}D for {filename}"
        assert boundary.min() >= 0.0 and boundary.max() <= 1.0, \
            f"[Error] Boundary values out of bounds [0.0, 1.0] for {filename}: min={boundary.min()}, max={boundary.max()}"
        # - normals: .npy format, float32. [-1.0, 1.0]
        normals = np.load(normals_path).astype(np.float32)
        assert normals.min() >= -1.0 - 1e-5 and normals.max() <= 1.0 + 1e-5, \
            f"[Error] Normal values out of bounds [-1.0, 1.0] for {filename}: min={normals.min()}, max={normals.max()}"
        norm_mag = np.sqrt(normals[:, :, 0]**2 + normals[:, :, 1]**2 + normals[:, :, 2]**2)
        valid_normal_mask = None
        if self.random_scale:
            valid_normal_mask = (norm_mag >= 0.01).astype(np.uint8)
            normals[valid_normal_mask == 0] = 0.0
        else:
            normals[norm_mag < 0.01] = self.ignore_value_normals
        # Augmentation
        image, depth, seg, boundary, normals = self.augment_nyu_data(
            image, depth, seg, boundary, normals, valid_normal_mask=valid_normal_mask, split=self.split,
        )
        return {
            'image': image, 
            'depth': depth, 
            'seg': seg, 
            'boundary': boundary, 
            'normals': normals, 
            'filename': filename
        }
