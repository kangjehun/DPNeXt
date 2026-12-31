import torch
import torch.nn as nn
import torch.nn.functional as F

class SiLogLoss(nn.Module):
    """ Scale-Invariant Logarithmic Loss """
    def __init__(self, lambd=0.5, eps=1e-6):
        super().__init__()
        self.lambd = lambd
        self.eps = eps

    def forward(self, pred, target, dmin=1e-3, dmax=80.0, mask=None):
        """
        pred (metric depth): (B, H, W)
        target (metric depth): (B, H, W)
        mask (optional): (B, H, W)
        """
        # Size check
        assert pred.dim() == 3, f'Expected (B, H, W), got {pred.shape}'
        assert target.dim() == 3, f'Expected (B, H, W), got {target.shape}'
        if mask is not None:
            assert mask.dim() == 3, f'Expected (B, H, W), got {mask.shape}'
        ph, pw = pred.size(1), pred.size(2)
        h, w = target.size(1), target.size(2)
        assert ph == h and pw == w, f'Size mismatch: pred {ph}x{pw} vs target {h}x{w}'
        # Valid Mask (Depth Range)
        valid_mask = (target >= dmin) & (target <= dmax)
        # Apply Boundary Mask if provided
        if mask is not None:
            valid_mask = valid_mask & (mask > 0)
        # If no valid pixels, return zero loss
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        diff_log = torch.log(target[valid_mask]) - torch.log(pred[valid_mask])
        variance = torch.pow(diff_log, 2).mean() - self.lambd * torch.pow(diff_log.mean(), 2)
        loss = torch.sqrt(torch.relu(variance) + self.eps)
        return loss

class CrossEntropy(nn.Module):
    """ Standard Cross Entropy Loss """
    def __init__(self, ignore_index=19, weight=None):
        super(CrossEntropy, self).__init__()
        self.ignore_index = ignore_index
        # Use reduction='none' to manually handle the mask later
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index, 
            reduction='none'
        )
        self.kept_ratio = 1.0 # For compatibility with OHEM CE Loss
        
    def forward(self, pred, target, mask=None):
        """
        pred (logits): (B, C, H, W)
        target (class indices): (B, H, W)
        mask (optional): (B, H, W)
        """
        # Size Check
        assert pred.dim() == 4, f'Expected pred (B, C, H, W), got {pred.shape}'
        assert target.dim() == 3, f'Expected target (B, H, W), got {target.shape}'
        if mask is not None:
            assert mask.dim() == 3, f'Expected mask (B, H, W), got {mask.shape}'
        ph, pw = pred.size(2), pred.size(3)
        h, w = target.size(1), target.size(2)
        assert ph == h and pw == w, f'Size mismatch: pred {ph}x{pw} vs target {h}x{w}'
        # Calculate Losses
        pixel_losses = self.criterion(pred, target)
        # Valid Mask (ignore index & optional mask)
        valid_mask = (target != self.ignore_index)
        if mask is not None:
            valid_mask = valid_mask & (mask > 0)
        # If no valid pixels, return zero loss
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        # Return the mean loss over all valid/masked pixels
        return pixel_losses[valid_mask].mean()

class OHEMCrossEntropy(nn.Module):
    """ Online Hard Example Mining Cross Entropy Loss """
    def __init__(self, ignore_index=19, thres=0.9, min_kept_ratio=1.0/8.0, weight=None):
        super(OHEMCrossEntropy, self).__init__()
        self.ignore_index = ignore_index
        self.thresh = float(thres)
        self.min_kept_ratio = float(min_kept_ratio) # e.g., 518*518 x 1/8 = 33540 (cityscapes)
        assert 0.0 < self.min_kept_ratio <= 1.0, 'min_kept_ratio must be in (0, 1]'
        # Base Criterion
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,                  # None = uniform weights
            ignore_index=ignore_index,      # ignore label
            reduction='none'                # pixel-wise loss
        )
        self.kept_ratio = 0.0 # for debug
        
    def forward(self, pred, target, mask=None):
        """
        pred (logits): (B, C, H, W)
        target (class indices): (B, H, W)
        mask (optional): (B, H, W)
        """
        # Size Check
        assert pred.dim() == 4, f'Expected pred (B, C, H, W), got {pred.shape}'
        assert target.dim() == 3, f'Expected target (B, H, W), got {target.shape}'
        if mask is not None:
            assert mask.dim() == 3, f'Expected mask (B, H, W), got {mask.shape}'
        ph, pw = pred.size(2), pred.size(3)
        h, w = target.size(1), target.size(2)
        assert ph == h and pw == w, f'Size mismatch: pred {ph}x{pw} vs target {h}x{w}'
        # Probability Calculation
        prob = F.softmax(pred, dim=1)
        # Valid Mask (ignore index & optional mask)
        target_flat = target.view(-1)
        valid_mask = target_flat != self.ignore_index
        if mask is not None:
            mask_flat = mask.view(-1)
            valid_mask = valid_mask & (mask_flat > 0)
        # If no valid pixels, return zero loss
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        # Filter Valid Data
        valid_target = target_flat[valid_mask] # (N_valid,), y_i
        prob_flat = prob.permute(0, 2, 3, 1).reshape(-1, pred.size(1)) # (N=B*H*W, C)
        valid_prob = prob_flat[valid_mask] # (N_valid, C)
        prob_gt = valid_prob.gather(1, valid_target.unsqueeze(1)).squeeze(1) # (N_valid,), p_i,yi
        # Calculate Losses (Standard CE)
        pixel_losses = self.criterion(pred, target).view(-1)
        valid_losses = pixel_losses[valid_mask] # (N_valid,)
        # OHEM Logic
        sorted_prob, sort_idx = torch.sort(prob_gt, descending=False)
        n_valid = valid_losses.numel()
        n_kept = int(self.min_kept_ratio * n_valid)
        n_kept = max(1, n_kept)
        if n_kept < n_valid:
            threshold_val = max(self.thresh, sorted_prob[n_kept - 1].item())
        else:
            threshold_val = self.thresh
        hard_mask = prob_gt <= threshold_val # (N_valid,)
        # Compute Final Mean Loss on Hard Examples
        if hard_mask.sum() == 0:
            hard_indices = sort_idx[:n_kept]
            loss = valid_losses[hard_indices].mean()
            self.kept_ratio = n_kept / n_valid
        else:
            loss = valid_losses[hard_mask].mean()
            self.kept_ratio = hard_mask.sum().item() / n_valid
        return loss

class BoundaryLoss(nn.Module):
    """ Boundary Loss using Dynamic Weighted BCE with Logits """
    def __init__(self):
        super(BoundaryLoss, self).__init__()
        
    def weighted_bce(self, pred, target):
        logits = pred.reshape(-1)
        target_flat = target.reshape(-1)
        # Valid Mask
        valid_mask = (target_flat == 0) | (target_flat == 1)
        # if no valid pixels, return zero loss
        if not valid_mask.any():
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        valid_logits = logits[valid_mask]
        valid_target = target_flat[valid_mask]
        # Identify positive and negative samples
        pos_index = (valid_target == 1)
        neg_index = (valid_target == 0)
        pos_num = pos_index.sum()
        neg_num = neg_index.sum()
        sum_num = pos_num + neg_num
        if pos_num == 0 or neg_num == 0:
            return F.binary_cross_entropy_with_logits(valid_logits, valid_target, reduction='mean')
        # Balance weights dynamically
        weight = torch.zeros_like(valid_logits)
        weight[pos_index] = neg_num * 1.0 / sum_num
        weight[neg_index] = pos_num * 1.0 / sum_num
        loss = F.binary_cross_entropy_with_logits(valid_logits, valid_target, weight=weight, reduction='mean')
        return loss
    
    def forward(self, pred, target, mask=None):
        """
        pred: (B, H, W) boundary logits
        gt: (B, H, W) binary ground truth
        mask: (optional) (B, H, W)
        """
        # Size Check
        assert pred.dim() == 3, f'Expected (B, H, W), got {pred.shape}'
        assert target.dim() == 3, f'Expected (B, H, W), got {target.shape}'
        ph, pw = pred.size(1), pred.size(2)
        h, w = target.size(1), target.size(2)
        assert ph == h and pw == w, f'Size mismatch: pred {ph}x{pw} vs target {h}x{w}'
        if mask is not None:
            # Valid Mask
            valid_mask = ((target == 0) | (target == 1)).float()
            safe_target = target.clamp(0, 1)
            # Standard BCE With Logits
            bce_loss = F.binary_cross_entropy_with_logits(pred, safe_target, reduction='none')
            # Apply the mask and take the mean
            return (bce_loss * mask * valid_mask).mean()
        return self.weighted_bce(pred, target)

class BoundaryAwareLoss(nn.Module):
    """ Boundary-Aware Loss that combines a base loss with boundary-aware weighting """
    def __init__(self, base_loss_fn, threshold=0.8):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.threshold = threshold

    def forward(self, pred, target, boundary_prob):
        """
        pred: (B, C, H, W) or (B, H, W)
        target: (B, H, W) or (B, C, H, W)
        boundary_prob: (B, H, W), [0, 1]
        """
        # Size Check
        assert pred.dim() in [3, 4], f'Expected pred (B, C, H, W) or (B, H, W), got {pred.shape}'
        assert target.dim() in [3, 4], f'Expected target (B, C, H, W) or (B, H, W), got {target.shape}'
        assert boundary_prob.dim() == 3, f'Expected boundary_prob (B, H, W), got {boundary_prob.shape}'
        ph, pw = pred.shape[-2], pred.shape[-1]
        th, tw = target.shape[-2], target.shape[-1]
        bh, bw = boundary_prob.shape[-2], boundary_prob.shape[-1]
        assert ph == th and pw == tw, f'Size mismatch: pred {ph}x{pw} vs target {th}x{tw}'
        assert bh == th and bw == tw, f'Size mismatch: boundary_prob {bh}x{bw} vs target {th}x{tw}'
        # Create Boundary Mask
        boundary_mask = (boundary_prob > self.threshold).float()
        return self.base_loss_fn(pred, target, mask=boundary_mask)
    
class NormalsLoss(nn.Module):
    """ L1 Loss for Surface Normals with ignore regions """
    def __init__(self, ignore_value=255.0):
        super().__init__()
        self.ignore_value = ignore_value

    def forward(self, pred, target, mask=None):
        """
        pred: (B, 3, H, W), normalized
        target: (B, 3, H, W), normalized
        mask (optional): (B, H, W)
        """
        # Size Check
        assert pred.dim() == 4 and pred.size(1) == 3, f'Expected pred (B, 3, H, W), got {pred.shape}'
        assert target.dim() == 4 and target.size(1) == 3, f'Expected target (B, 3, H, W), got {target.shape}'
        if mask is not None:
            assert mask.dim() == 3, f'Expected mask (B, H, W), got {mask.shape}'
        ph, pw = pred.size(2), pred.size(3)
        h, w = target.size(2), target.size(3)
        assert ph == h and pw == w, f'Size mismatch: pred {ph}x{pw} vs target {h}x{w}'
        # Valid Mask
        valid_mask = (target != self.ignore_value).all(dim=1, keepdim=True) # (B, 1, H, W)
        if mask is not None:
            valid_mask = valid_mask & (mask.unsqueeze(1) > 0)
        n_valid = valid_mask.sum().item()
        # If no valid pixels, return zero loss
        if n_valid == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        # Extract only valid pixels
        masked_pred = torch.masked_select(pred, valid_mask.expand_as(pred))
        masked_target = torch.masked_select(target, valid_mask.expand_as(target))
        # Compute L1 Loss
        loss = F.l1_loss(masked_pred, masked_target, reduction='mean')
        return loss
