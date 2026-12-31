import math
import torch

import torch.nn.functional as F

def get_gaussian_window(height, width, sigma=0.5, device='cpu'):
    """ Helper function to create a 2D Gaussian window for blending """
    # Create 1D Gaussian distributions
    h_dist = torch.linspace(-(height // 2), height // 2, height, device=device)
    w_dist = torch.linspace(-(width // 2), width // 2, width, device=device)
    # Calculate Standard Deviation based on sigma
    # ex. sigma=1/3 means 3 standard deviations fit in the half-window, ensuring edges are near zero
    std_h = sigma * (height / 2)
    std_w = sigma * (width / 2)
    # Gaussian Formula: exp(-0.5 * (x / std)^2)
    h_gauss = torch.exp(-0.5 * (h_dist / std_h) ** 2)
    w_gauss = torch.exp(-0.5 * (w_dist / std_w) ** 2)
    # Create 2D map via outer product
    window_2d = torch.ger(h_gauss, w_gauss)     # Bivariate (2D) Gaussian Distribution
    window_2d = torch.clamp(window_2d, min=0.1) # Avoid extremely small values
    # Reshape to (1, 1, H, W) for broadcasting
    return window_2d.unsqueeze(0).unsqueeze(0)

def sliding_window_inference(model, image, window_size, flip_test=False, overlap=0.5):
    """
    Sliding window inference with Gaussian Blending
    Args:
        model: The trained MTL model
        image: Input tensor (B, C, H, W)
        window_size: Tuple (h_crop, w_crop)
        flip_test: Boolean, whether to use horizontal flip augmentation
        overlap: Float between 0 and 1, ratio of overlap between windows
    Returns:
        pred_depth: (B, 1, H, W)
        pred_seg: (B, num_classes, H, W)
    """
    B, _, H, W = image.shape
    h_crop, w_crop = window_size
    # Padding
    pad_h = max(0, h_crop - H)
    pad_w = max(0, w_crop - W)
    if pad_h > 0 or pad_w > 0:
        image = F.pad(image, (0, pad_w, 0, pad_h), mode='constant', value=0)
    _, _, H_p, W_p = image.shape
    # Create Gaussian Window
    window_map = get_gaussian_window(h_crop, w_crop, sigma=1.0/3.0, device=image.device)
    # Initialize accumulators
    accumulators = {}
    count_map = torch.zeros((B, 1, H_p, W_p), dtype=torch.float32, device=image.device)
    # Calculate stride
    stride_h = int(math.ceil(h_crop * (1 - overlap)))
    stride_w = int(math.ceil(w_crop * (1 - overlap)))
    # Calculate grid coordinates
    rows_steps = int(math.ceil((H_p - h_crop) / stride_h)) + 1 if H_p > h_crop else 1
    cols_steps = int(math.ceil((W_p - w_crop) / stride_w)) + 1 if W_p > w_crop else 1
    model.eval()
    # Sliding Loop
    for r in range(rows_steps):
        for c in range(cols_steps):
            # Calculate coordinates
            y1 = r * stride_h
            x1 = c * stride_w
            y2 = y1 + h_crop
            x2 = x1 + w_crop
            # Adjust if we go out of bounds (Shift back instead of padding)
            if y2 > H_p: y1, y2 = H_p - h_crop, H_p
            if x2 > W_p: x1, x2 = W_p - w_crop, W_p
            # Crop
            crop = image[:, :, y1:y2, x1:x2]
            # Forward Pass
            with torch.no_grad():
                out_dict = model(crop)
                # Convert logits to probabilities
                out_dict['semantic_segmentation'] = F.softmax(out_dict['semantic_segmentation'], dim=1)
                if 'boundary' in out_dict:
                    out_dict['boundary'] = torch.sigmoid(out_dict['boundary'])
                # Flip Test (TTA)
                if flip_test:
                    crop_flipped = torch.flip(crop, dims=[3])
                    out_dict_flip = model(crop_flipped)
                    # Convert flipped logits to probabilities
                    out_dict_flip['semantic_segmentation'] = F.softmax(out_dict_flip['semantic_segmentation'], dim=1)
                    if 'boundary' in out_dict_flip:
                        out_dict_flip['boundary'] = torch.sigmoid(out_dict_flip['boundary'])
                    # Fuse flipped outputs
                    for k, v in out_dict.items():
                        v_flip = out_dict_flip.get(k)
                        v_flip = torch.flip(v_flip, dims=[3]) # Flip back
                        if k == 'normals': 
                            v_flip[:, 0, :, :] *= -1.0 # Invert X-axis for normals
                        out_dict[k] = (v + v_flip) / 2.0
            # Accumulate
            for k, v in out_dict.items():
                if k not in accumulators:
                    C_out = v.shape[1]
                    accumulators[k] = torch.zeros((B, C_out, H_p, W_p), dtype=torch.float32, device=image.device)
                accumulators[k][:, :, y1:y2, x1:x2] += v * window_map
            count_map[:, :, y1:y2, x1:x2] += window_map
    # Normalize and Return
    final_output = {}
    for k, v in accumulators.items():
        avg_v = v / count_map
        # Convert averaged probabilities BACK to pseudo-logits for loss calculations
        if k == 'semantic_segmentation':
            res = torch.log(avg_v.clamp(min=1e-8))
        elif k == 'boundary':
            res = torch.logit(avg_v.clamp(min=1e-7, max=1.0 - 1e-7))
        elif k == 'normals':
            norm = torch.norm(avg_v, p=2, dim=1, keepdim=True)
            res = avg_v / (norm + 1e-12)
        else:
            res = avg_v
        final_output[k] = res[:, :, :H, :W]
    return final_output