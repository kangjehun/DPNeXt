import torch
import torch.nn.functional as F

def depth_preprocessing(pred, gt_depth, d_min, d_max):
    """ Preprocess depth predictions and ground truth for depth evaluation """
    pred = torch.nan_to_num(pred, nan=d_max, posinf=d_max, neginf=d_min)
    pred = torch.clamp(pred, min=d_min, max=d_max)
    valid_mask = (gt_depth > d_min) & (gt_depth < d_max)
    # Extract Valid Pixels
    pred_valid = pred[valid_mask]
    gt_valid = gt_depth[valid_mask]
    return pred_valid, gt_valid

def eval_depth(pred, target):
    """ Calculates depth metrics between valid prediction and target pixels """
    assert pred.shape == target.shape
    if pred.numel() == 0:
        raise ValueError('No valid depth pixels available for evaluation')
    # Threshold Accuracy
    thresh = torch.maximum((target / pred), (pred / target))
    d1 = (thresh < 1.25).float().mean()
    d2 = (thresh < 1.25 ** 2).float().mean()
    d3 = (thresh < 1.25 ** 3).float().mean()
    # Error Metrics
    diff = target - pred
    diff_log = torch.log(target) - torch.log(pred)
    abs_rel = torch.mean(torch.abs(diff) / target)
    sq_rel = torch.mean((diff ** 2) / target)
    rmse = torch.sqrt((diff ** 2).mean())
    rmse_log = torch.sqrt((diff_log ** 2).mean())
    silog_var = torch.mean(diff_log ** 2) - torch.mean(diff_log) ** 2
    silog = torch.sqrt(torch.clamp(silog_var, min=0.0)) * 100
    log10 = (torch.abs(torch.log10(target) - torch.log10(pred))).mean()
    return {
        'd1': d1.item(),
        'd2': d2.item(),
        'd3': d3.item(),
        'abs_rel': abs_rel.item(),
        'sq_rel': sq_rel.item(),
        'rmse': rmse.item(),
        'rmse_log': rmse_log.item(),
        'log10': log10.item(),
        'silog': silog.item()
    }
