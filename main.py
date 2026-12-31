import os
import cv2
import time
import torch

import numpy as np
import torch.optim as optim
import torch.nn.functional as F

import utils.log as log
import utils.metrics as metrics

from torchmetrics import JaccardIndex
from tensorboardX import SummaryWriter
from datetime import timedelta
from tqdm import tqdm
from accelerate import Accelerator, DistributedDataParallelKwargs

from thop import profile

from utils.utils import NestedDict
from utils.loss import SiLogLoss, OHEMCrossEntropy, CrossEntropy, BoundaryLoss, BoundaryAwareLoss, NormalsLoss
from configs.options import Options
from dataset.dataset import DatasetHandler

from utils.utils import print_colored, print_header
from utils.utils import generate_datetime_string, check_and_make_dirs
from utils.train import check_system_capabilities, load_checkpoint
from utils.test import sliding_window_inference

from dataset.cityscapes.labels import trainID2color as cityscapes_trainID2color
from dataset.nyuv2.labels import trainID2color as nyuv2_trainID2color

from model.DPNeXt.model import DPNeXt

# PyTorch & CUDA Configurations
torch._dynamo.config.optimize_ddp = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def main():
    ### Accelerator ###
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    check_system_capabilities(accelerator)
    ### Configs ###
    opt = Options()
    args = opt.initialize().parse_args()
    if args.mode == 'speed':
        speed(args)
        return
    exp_name = args.exp_name + '_' + generate_datetime_string()
    ### Logging ###
    log_dir = os.path.join(args.log_dir, args.mode, exp_name)
    log_txt = os.path.join(log_dir, 'logs.txt')
    result_dir = os.path.join(log_dir, 'results')
    writer = None
    if accelerator.is_main_process:
        check_and_make_dirs(log_dir)
        log.log_args_to_txt(log_txt, args)
        writer = SummaryWriter(logdir=log_dir) if args.mode == 'train' else None
        check_and_make_dirs(result_dir)
    accelerator.wait_for_everyone()
    ### Dataset & DataLoader ###
    dataset_path = os.path.join(args.dataset_path, args.dataset.upper())
    train_loader, val_loader = None, None
    if args.mode == 'train':
        train_dataset = DatasetHandler.get_dataset(
            dataset_name=args.dataset,
            data_path=dataset_path,
            split='train',
            crop_size=args.crop_size,
            random_scale=args.random_scale,
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
        )
    val_dataset = DatasetHandler.get_dataset(
        dataset_name=args.dataset, 
        data_path=dataset_path,
        split='val',
        crop_size=args.crop_size,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )
    if args.dataset.lower() == 'cityscapes':
        trainID2color = cityscapes_trainID2color
    elif args.dataset.lower() == 'nyuv2':
        trainID2color = nyuv2_trainID2color
    else:
        print_colored(f'[Error] Dataset {args.dataset} not supported yet', 'bright_red')
        raise NotImplementedError(f'Dataset not supported yet')
    ### Model ###
    model = DPNeXt(
        args=args,
        d_min=val_dataset.dmin,
        d_max=val_dataset.dmax,
        num_classes=val_dataset.num_classes
    )
    if accelerator.num_processes > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if accelerator.is_main_process:
            print_colored('✓ SyncBatchNorm: Enabled (Multi-GPU)', 'bright_yellow')
    else:
        if accelerator.is_main_process:
            print_colored('✓ SyncBatchNorm: Disabled (Single GPU)', 'bright_yellow')
    ### Loss Functions ###
    criterions = NestedDict()
    criterions['d'] = SiLogLoss()
    if args.decoder == 'dpt':
        criterions['s'] = CrossEntropy(ignore_index=val_loader.dataset.ignore_index)
    elif args.decoder == 'dpnext':
        criterions['s'] = OHEMCrossEntropy(ignore_index=val_loader.dataset.ignore_index)
    criterions['b'] = BoundaryLoss()
    if args.dataset.lower() == 'nyuv2':
        criterions['n'] = NormalsLoss(ignore_value=val_loader.dataset.ignore_value_normals)
    if model.boundary_head is not None:
        criterions['bas'] = BoundaryAwareLoss(base_loss_fn=criterions['s'])
        criterions['bad'] = BoundaryAwareLoss(base_loss_fn=criterions['d'])
    ### Optimizer & Scheduler ###
    optimizer, scheduler = None, None
    if args.mode == 'train':
        # Optimizer
        param_groups = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1 or name.endswith(".bias"): 
                param_groups.append({'params': param, 'weight_decay': 0.0})
            else:
                param_groups.append({'params': param, 'weight_decay': args.weight_decay})
        optimizer = optim.AdamW(param_groups, lr=args.base_lr, betas=(0.9, 0.999))
        model, optimizer, train_loader, val_loader = accelerator.prepare(
            model, optimizer, train_loader, val_loader
        )
        # Scheduler
        steps_per_epoch = len(train_loader)
        total_steps = args.epochs * steps_per_epoch
        warmup_steps = max(int(args.warmup_ratio * total_steps), 1)
        warmup_sch = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, total_iters=warmup_steps)
        main_sch = optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=1.0)
        scheduler = optim.lr_scheduler.ChainedScheduler([warmup_sch, main_sch])
    else:
        model, val_loader = accelerator.prepare(model, val_loader)
    unwrapped_model = accelerator.unwrap_model(model)
    if accelerator.is_main_process:
        log.log_model_summary(log_txt, unwrapped_model, 'DPNeXt')
    ### MAIN LOOP ###
    if args.mode == 'train':
        start_epoch = 1
        global_step = 0
        # Train Loop
        if accelerator.is_main_process:
            print_header('Train Loop', ' ', 80, 'bright_cyan')
        epoch_timer = log.AverageMeter()
        train_timer = log.AverageMeter()
        valid_timer = log.AverageMeter()
        e_start = time.time()
        for epoch in range(start_epoch, args.epochs + 1):
            # Train
            t_start = time.time()
            global_step = train(
                train_loader=train_loader,
                model=model,
                criterions=criterions,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                args=args,
                accelerator=accelerator,
                global_step=global_step,
                writer=writer,
            )
            train_timer.update(time.time() - t_start)
            # Save
            accelerator.wait_for_everyone()
            if epoch % args.model_save_freq == 0 and accelerator.is_main_process:
                unwrapped_model = accelerator.unwrap_model(model)
                save_dict = {
                    'model': unwrapped_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'global_step': global_step,
                }
                if scheduler is not None:
                    save_dict['scheduler'] = scheduler.state_dict()
                torch.save(save_dict, os.path.join(log_dir, f'epoch_{epoch:02d}_model.ckpt'))
                log_msg = '📥 ' + '[SAVED]' + f'epoch_{epoch:02d}_model.ckpt'
                print_colored(log_msg, 'bright_blue')
            accelerator.wait_for_everyone()
            # Valid
            if epoch % args.val_freq == 0:
                v_start = time.time()
                valid(
                    val_loader=val_loader,
                    model=model,
                    epoch=epoch, 
                    args=args, 
                    accelerator=accelerator, 
                    writer=writer, 
                    log_txt=log_txt,
                    result_dir=result_dir,
                    trainID2color=trainID2color,
                )
                valid_timer.update(time.time() - v_start)
            # ETA
            if valid_timer.count > 0 and accelerator.is_main_process:
                remaining_epochs = args.epochs - epoch
                remaining_validations = 0
                for e in range(epoch + 1, args.epochs + 1):
                    if e % args.val_freq == 0:
                        remaining_validations += 1
                left_time = (train_timer.avg * remaining_epochs) + (valid_timer.avg * remaining_validations)
                eta_msg = str(timedelta(seconds=int(left_time)))
                print_colored(f'⏳ ETA: {eta_msg}', 'bright_yellow')
        epoch_timer.update(time.time() - e_start)
        # Final Logs
        if accelerator.is_main_process:
            print_colored(f'🏁 Total Training Time: {str(timedelta(seconds=int(epoch_timer.sum)))}', 'bright_green')
            with open(log_txt, 'a') as f:
                f.write(f'Total Training Time: {str(timedelta(seconds=int(epoch_timer.sum)))}\n')
    elif args.mode == 'test':
        # Test Loop
        if accelerator.is_main_process:
            print_header('Test Loop', ' ', 80, 'bright_cyan')
        # Load Model
        load_checkpoint(accelerator, args.checkpoint, model, optimizer, scheduler)
        if accelerator.is_main_process:
            print_colored(f'✓ Loaded model from {args.checkpoint}', 'bright_yellow')
        test(
            test_loader=val_loader,
            model=model,
            args=args, 
            accelerator=accelerator, 
            log_txt=log_txt,
            result_dir=result_dir,
            trainID2color=trainID2color,
        )
    else:
        print_colored(f'[Error] Mode {args.mode} is not recognized', 'bright_red')
        raise NotImplementedError(f'Mode is not supported yet')

def speed(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.dataset.lower() != 'nyuv2':
        raise ValueError("speed mode only supports '--dataset nyuv2'")
    d_min, d_max, num_classes = 1e-3, 10.0, 40
    model = DPNeXt(args=args, d_min=d_min, d_max=d_max, num_classes=num_classes).to(device).eval()

    height, width = args.speed_resolution
    dummy_input = torch.randn(1, 3, height, width, device=device)
    total_params = sum(parameter.numel() for parameter in model.parameters()) / 1e6
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ) / 1e6

    with torch.no_grad():
        macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
    gflops = macs * 2 / 1e9

    warmup_iterations = 50
    benchmark_iterations = 1000
    with torch.inference_mode():
        for _ in tqdm(range(warmup_iterations), desc='Warmup', leave=False):
            model(dummy_input)
        if device.type == 'cuda':
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in tqdm(range(benchmark_iterations), desc='Benchmark', leave=True):
                model(dummy_input)
            end_event.record()
            torch.cuda.synchronize()
            elapsed_seconds = start_event.elapsed_time(end_event) / 1000.0
        else:
            start_time = time.perf_counter()
            for _ in tqdm(range(benchmark_iterations), desc='Benchmark', leave=True):
                model(dummy_input)
            elapsed_seconds = time.perf_counter() - start_time

    fps = benchmark_iterations / elapsed_seconds
    print_header('Speed Benchmark', ' ', 80, 'bright_green')
    print_colored(f'Resolution: {height} x {width}', 'bright_yellow')
    print_colored(f'FPS       : {fps:.2f} [Hz]', 'bright_green')
    print_colored(f'GFLOPs    : {gflops:.2f} [G]', 'bright_green')
    print_colored(f'Params (Total)    : {total_params:.2f} [M]', 'bright_green')
    print_colored(f'Params (Trainable): {trainable_params:.2f} [M]', 'bright_green')

def train(
        train_loader, 
        model, 
        criterions, 
        optimizer, 
        scheduler,
        epoch, 
        args, 
        accelerator, 
        global_step, 
        writer,
    ):
    # Unpack Criterions
    criterion_d = criterions['d']
    criterion_s = criterions['s']
    criterion_b = criterions['b']
    criterion_n = criterions.get('n')
    criterion_bas = criterions.get('bas')
    criterion_bad = criterions.get('bad')
    # Meters
    meters = NestedDict({
        'total':    log.AverageMeter(),
        'depth':    log.AverageMeter(),
        'seg':      log.AverageMeter(),
        'boundary': log.AverageMeter(),
        'bad':      log.AverageMeter(),
        'bas':      log.AverageMeter(),
        'normals':  log.AverageMeter(),
        'kept_ratio': log.AverageMeter(),
    })
    model.train()
    # Depth Constants
    unwrapped_model = accelerator.unwrap_model(model)
    dmin = unwrapped_model.d_min
    dmax = unwrapped_model.d_max
    for batch_idx, batch in enumerate(train_loader):
        global_step += 1
        # Data Preparation
        input_RGB = batch['image']                               # (B, C, H, W), torch.float32, normalized
        depth_gt_log = batch['depth']                            # (B, H, W), torch.float32, normalized, log scale
        scale_factor = torch.log(torch.tensor(dmax / dmin, device=accelerator.device))
        depth_gt = dmin * torch.exp(depth_gt_log * scale_factor) # (B, H, W), torch.float32, metric scale
        seg_gt = batch['seg']                                    # (B, H, W), torch.long, class indices
        boundary_gt = batch['boundary']                          # (B, H, W), torch.float32, binary edge map
        filenames = batch['filename']                            # (B,), list of strings
        normals_gt = batch.get('normals', None)                  # (B, 3, H, W), torch.float32, normalized to [-1, 1], optional
        # Forward
        preds = model(input_RGB)
        # Unpack Prediction
        pred_depth = preds['depth']                 # (B, 1, H, W), torch.float32, normalized, metric scale
        pred_seg = preds['semantic_segmentation']   # (B, num_classes, H, W), torch.float32, logits
        pred_boundary = preds.get('boundary', None) # (B, 1, H, W), torch.float32, boundary confidence
        pred_normals = preds.get('normals', None)   # (B, 3, H, W), torch.float32, normalized to [-1, 1], optional
        pred_depth = pred_depth.squeeze(1)              # (B, H, W)
        if pred_boundary is not None:
            pred_boundary = pred_boundary.squeeze(1)    # (B, H, W)
        # Loss
        loss_model = torch.tensor(0.0, device=accelerator.device)
        # depth loss
        l_depth = criterion_d(pred_depth, depth_gt, dmin, dmax)
        meters['depth'].update(l_depth.item(), input_RGB.size(0))
        # seg loss
        l_seg = criterion_s(pred_seg, seg_gt)
        meters['seg'].update(l_seg.item(), input_RGB.size(0))
        meters['kept_ratio'].update(criterion_s.kept_ratio, input_RGB.size(0))
        # boundary loss
        l_b = torch.tensor(0.0, device=accelerator.device)
        if pred_boundary is not None:
            l_b = criterion_b(pred_boundary, boundary_gt)
            meters['boundary'].update(l_b.item(), input_RGB.size(0))
        # surface normals loss
        l_n = torch.tensor(0.0, device=accelerator.device)
        if args.dataset.lower() == 'nyuv2':
            l_n = criterion_n(pred_normals, normals_gt)
            meters['normals'].update(l_n.item(), input_RGB.size(0))
        # boundary-aware losses
        l_bas = torch.tensor(0.0, device=accelerator.device)
        l_bad = torch.tensor(0.0, device=accelerator.device)
        if pred_boundary is not None:
            l_bad = criterion_bad(pred_depth, depth_gt, boundary_gt)
            meters['bad'].update(l_bad.item(), input_RGB.size(0))
            l_bas = criterion_bas(pred_seg, seg_gt, boundary_gt)
            meters['bas'].update(l_bas.item(), input_RGB.size(0))
        # Total Loss
        loss_seg_group = args.w_seg * l_seg + 0.4 * l_bas
        loss_depth_group = args.w_depth * l_depth + 0.4 * l_bad
        active_losses = [loss_depth_group, loss_seg_group]
        if pred_boundary is not None:
            loss_boundary_group = args.w_boundary * l_b
            active_losses.append(loss_boundary_group)
        if args.dataset.lower() == 'nyuv2':
            loss_normals_group = args.w_normal * l_n
            active_losses.append(loss_normals_group)
        loss_model = sum(active_losses)
        meters['total'].update(loss_model.item(), input_RGB.size(0))
        # Optimization
        optimizer.zero_grad()
        accelerator.backward(loss_model)
        optimizer.step()
        scheduler.step()
        # Logging
        if accelerator.is_main_process:
            # Console
            current_lr = optimizer.param_groups[0]['lr']
            print_colored(
                f'🚀 [Epoch {epoch}] Batch {batch_idx+1}/{len(train_loader)} '
                f'Loss: {meters.total.val:.4f} ({meters.total.avg:.4f}) '
                f'LR: {current_lr:.2e}',
                'bright_white'
            )
            # Tensorboard
            if global_step % args.log_freq == 0 and writer is not None:
                writer.add_scalar('Train/Loss/Total', meters.total.avg, global_step)
                writer.add_scalar('Train/Loss/Depth', meters.depth.avg, global_step)
                writer.add_scalar('Train/Loss/Seg', meters.seg.avg, global_step)
                if pred_boundary is not None:
                    writer.add_scalar('Train/Loss/Boundary', meters.boundary.avg, global_step)
                if args.dataset.lower() == 'nyuv2':
                    writer.add_scalar('Train/Loss/Normals', meters.normals.avg, global_step)
                writer.add_scalar('Train/Debug/KeptRatio', meters.kept_ratio.avg, global_step)
                if pred_boundary is not None:
                    writer.add_scalar('Train/Loss/BAD', meters.bad.avg, global_step)
                    writer.add_scalar('Train/Loss/BAS', meters.bas.avg, global_step)
                # Reset after logging
                for m in meters.values():
                    m.reset()
    return global_step

def valid(
        val_loader, 
        model,
        epoch, 
        args, 
        accelerator, 
        writer,
        log_txt,
        result_dir,
        trainID2color,
    ):
    model.eval()
    # Metrics
    # Segmentation (JaccardIndex)
    seg_metric = JaccardIndex(
        task='multiclass', 
        num_classes=val_loader.dataset.num_classes,
        ignore_index=val_loader.dataset.ignore_index,
        average='none' # per-class IoU
    ).to(accelerator.device)
    # depth (d1, RMSE)
    depth_metric = {'d1': log.AverageMeter(), 'rmse': log.AverageMeter()}
    # Depth Constants
    dmin, dmax = val_loader.dataset.dmin, val_loader.dataset.dmax
    # Validation Loop
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc=f'Validating Epoch {epoch}', disable=not accelerator.is_main_process)):
            # Data Preparation
            input_RGB = batch['image']              # (B, C, H, W)
            depth_gt_log = batch['depth']           # (B, H, W) log scale, normalized
            scale_factor = torch.log(torch.tensor(dmax / dmin, device=accelerator.device))
            depth_gt = dmin * torch.exp(depth_gt_log * scale_factor) # (B, H, W)
            seg_gt = batch['seg']                   # (B, H, W)
            filename = batch['filename'][0]
            assert input_RGB.shape[0] == 1, "Batch size must be 1 for validation"
            if args.dataset.lower() == 'cityscapes':
                preds = sliding_window_inference(
                    model=model,
                    image=input_RGB,
                    window_size=val_loader.dataset.crop_size,
                )
            elif args.dataset.lower() == 'nyuv2':
                _, _, orig_h, orig_w = input_RGB.shape
                crop_h, crop_w = val_loader.dataset.crop_size
                input_resized = F.interpolate(input_RGB, size=(crop_h, crop_w), mode='bilinear', align_corners=False)
                out_dict = model(input_resized)
                preds = {}
                for key, value in out_dict.items():
                    value_resized = F.interpolate(value, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                    if key == 'normals':
                        norm = torch.norm(value_resized, p=2, dim=1, keepdim=True)
                        preds[key] = value_resized / (norm + 1e-12)
                    elif key == 'depth':
                        preds[key] = torch.clamp(value_resized, min=dmin, max=dmax)
                    else:
                        preds[key] = value_resized
            else:
                print_colored(f'[Error] Unsupported dataset: {args.dataset}', 'bright_red')
                raise ValueError(f'Unsupported dataset: {args.dataset}')
            # Unpack Predictions
            pred_depth = preds['depth']                     # (B, 1, H, W), metric scale
            pred_seg = preds['semantic_segmentation']       # (B, C, H, W), logits
            pred_boundary = preds.get('boundary', None)     # (B, 1, H, W), logits, optional
            pred_normals = preds.get('normals', None)       # (B, 3, H, W), normalized, optional
            pred_depth = pred_depth.squeeze(1)              # (B, H, W), metric scale
            if pred_boundary is not None:
                pred_boundary = pred_boundary.squeeze(1)    # (B, H, W), logits, optional
            pred_seg_max = torch.argmax(pred_seg, dim=1)    # (B, H, W)
            pred_depth_all, depth_gt_all = accelerator.gather_for_metrics((pred_depth, depth_gt))
            pred_seg_max_all, seg_gt_all = accelerator.gather_for_metrics((pred_seg_max, seg_gt))
            # Update Metrics
            # seg
            seg_metric.update(pred_seg_max_all, seg_gt_all)
            # depth
            batch_size_gathered = pred_depth_all.shape[0]
            for i in range(batch_size_gathered):
                single_pred_depth = pred_depth_all[i:i+1]
                single_gt_depth = depth_gt_all[i:i+1]
                pred_valid, gt_valid = metrics.depth_preprocessing(single_pred_depth, single_gt_depth, dmin, dmax)
                depth_metrics = metrics.eval_depth(pred_valid, gt_valid)
                depth_metric['d1'].update(depth_metrics['d1'])
                depth_metric['rmse'].update(depth_metrics['rmse'])
            # Save Results
            result_save_freq = max(1, args.result_save_freq // accelerator.num_processes)
            if (batch_idx % result_save_freq == 0) and accelerator.is_main_process:
                # seg
                s_numpy = pred_seg_max[0].cpu().numpy().astype(np.uint8)
                h, w = s_numpy.shape
                s_vis = np.zeros((h, w, 3), dtype=np.uint8)
                for tid, color in trainID2color.items():
                    s_vis[s_numpy == tid] = color
                s_vis = cv2.cvtColor(s_vis, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(result_dir, f'ep{epoch}_{filename}_seg.png'), s_vis)
                # depth
                d_numpy = pred_depth[0].cpu().numpy()
                d_vis = (d_numpy - dmin) / (dmax - dmin)
                d_vis = (np.clip(d_vis, 0, 1) * 255).astype(np.uint8)
                d_vis = cv2.applyColorMap(d_vis, cv2.COLORMAP_MAGMA)
                cv2.imwrite(os.path.join(result_dir, f'ep{epoch}_{filename}_depth.png'), d_vis)
                # boundary
                if pred_boundary is not None:
                    b_numpy = torch.sigmoid(pred_boundary[0]).cpu().numpy()
                    b_vis = (b_numpy * 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(result_dir, f'ep{epoch}_{filename}_bound.png'), b_vis)
                # normals
                if pred_normals is not None:
                    n_numpy = pred_normals[0].cpu().numpy()
                    n_vis = ((n_numpy.transpose(1, 2, 0) + 1.0) / 2.0 * 255.0).astype(np.uint8)
                    n_vis = cv2.cvtColor(n_vis, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(result_dir, f'ep{epoch}_{filename}_normal.png'), n_vis)
        iou_per_class = seg_metric.compute()
        results = None
        if accelerator.is_main_process:
            # Final Aggregation of Metrics
            results = {}
            # depth
            results['d1'] = depth_metric['d1'].avg
            results['rmse'] = depth_metric['rmse'].avg
            # seg
            mIoU = torch.nanmean(iou_per_class).item() * 100.0
            results['mIoU'] = mIoU
            # JPS (Joint Performance Score)
            normalized_metrics = []
            # seg
            normalized_metrics.append(results['mIoU'] / 100.0)
            # depth
            normalized_metrics.append(max(0, 1.0 - (results['rmse'] / (dmax - dmin))))
            # JPS
            results['JPS'] = sum(normalized_metrics) / len(normalized_metrics)
            # Logging
            # console
            print_lines = [f'\n[Epoch {epoch} Val]']
            print_lines.append(f"JPS : {results['JPS']:.4f}")
            print_lines.append(f"mIoU: {results['mIoU']:.4f}[%]")
            print_lines.append(f"RMSE: {results['rmse']:.4f}[m]")
            print_lines.append(f"d1  : {results['d1']:.4f}")
            log_str = ' '.join(print_lines)
            print_colored(log_str, 'bright_green')
            # txt
            with open(log_txt, 'a') as f:
                f.write(log_str + '\n')
                f.write(log.display_result(results))
                f.write('\n')
            # tensorboard
            writer.add_scalar('Val/Metrics/JPS', results['JPS'], epoch)
            writer.add_scalar('Val/Metrics/mIoU', mIoU, epoch)
            writer.add_scalar('Val/Metrics/d1', results['d1'], epoch)
            writer.add_scalar('Val/Metrics/rmse', results['rmse'], epoch)
        return results

def test(
        test_loader, 
        model,
        args,
        accelerator,
        log_txt,
        result_dir,
        trainID2color,
    ):
    model.eval()
    # Metrics
    # Segmentation (JaccardIndex)
    seg_metric = JaccardIndex(
        task='multiclass',
        num_classes=test_loader.dataset.num_classes,
        ignore_index=test_loader.dataset.ignore_index,
        average='none' 
    ).to(accelerator.device)
    # Depth (d1, rmse)
    depth_metric = {'d1': log.AverageMeter(), 'rmse': log.AverageMeter()}
    # Depth Constants
    dmin, dmax = test_loader.dataset.dmin, test_loader.dataset.dmax
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc='Testing', disable=not accelerator.is_main_process)):
            # Data Preparation
            input_RGB = batch['image']
            depth_gt_log = batch['depth']
            scale_factor = torch.log(torch.tensor(dmax / dmin, device=accelerator.device))
            depth_gt = dmin * torch.exp(depth_gt_log * scale_factor)
            seg_gt = batch['seg']
            boundary_gt = batch['boundary']
            normals_gt = batch.get('normals', None)
            filename = batch['filename'][0]
            assert input_RGB.shape[0] == 1, "Batch size must be 1 for testing"
            # Forward
            if args.dataset.lower() == 'cityscapes':
                # Sliding Window Inference with Gaussian Blending
                preds = sliding_window_inference(
                    model=model,
                    image=input_RGB,
                    window_size=test_loader.dataset.crop_size,
                )
            elif args.dataset.lower() == 'nyuv2':
                _, _, orig_h, orig_w = input_RGB.shape
                crop_h, crop_w = test_loader.dataset.crop_size
                input_resized = F.interpolate(input_RGB, size=(crop_h, crop_w), mode='bilinear', align_corners=False)
                out_dict = model(input_resized)
                preds = {}
                for key, value in out_dict.items():
                    value_resized = F.interpolate(value, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                    if key == 'normals':
                        norm = torch.norm(value_resized, p=2, dim=1, keepdim=True)
                        preds[key] = value_resized / (norm + 1e-12)
                    elif key == 'depth':
                        preds[key] = torch.clamp(value_resized, min=dmin, max=dmax)
                    else:
                        preds[key] = value_resized
            else:
                print_colored(f'[Error] Unknown test_type: {args.test_type}', 'bright_red')
                raise ValueError(f'Unknown test_type: {args.test_type}')
            # Unpack Predictions
            pred_depth = preds['depth']                     # (B, 1, H, W), metric scale
            pred_seg = preds['semantic_segmentation']       # (B, C, H, W), logits
            pred_boundary = preds.get('boundary', None)     # (B, 1, H, W), logits, optional
            pred_normals = preds.get('normals', None)       # (B, 3, H, W), normalized, optional
            pred_depth = pred_depth.squeeze(1)              # (B, H, W), metric scale
            if pred_boundary is not None:
                pred_boundary = pred_boundary.squeeze(1)    # (B, H, W), logits, optional
            pred_seg_max = torch.argmax(pred_seg, dim=1)    # (B, H, W)
            # Gather Predictions and Ground Truths for Metrics (Multi-GPU Concatenation)
            pred_depth_all, depth_gt_all = accelerator.gather_for_metrics((pred_depth, depth_gt))
            pred_seg_max_all, seg_gt_all = accelerator.gather_for_metrics((pred_seg_max, seg_gt))
            # Update Metrics
            # seg
            seg_metric.update(pred_seg_max_all, seg_gt_all)
            # depth
            batch_size_gathered = pred_depth_all.shape[0]
            for i in range(batch_size_gathered):
                single_pred_depth = pred_depth_all[i:i+1]
                single_gt_depth = depth_gt_all[i:i+1]
                # Evaluate Depth per-image
                pred_valid, gt_valid = metrics.depth_preprocessing(single_pred_depth, single_gt_depth, dmin, dmax)
                depth_metrics = metrics.eval_depth(pred_valid, gt_valid)
                depth_metric['d1'].update(depth_metrics['d1'])
                depth_metric['rmse'].update(depth_metrics['rmse'])
            # Save Results
            result_save_freq = max(1, args.result_save_freq // accelerator.num_processes)
            if (batch_idx % result_save_freq == 0) and accelerator.is_main_process:
                # image
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(accelerator.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(accelerator.device)
                rgb_img = (input_RGB[0] * std + mean).clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                rgb_bgr = cv2.cvtColor((rgb_img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(result_dir, f'{filename}_rgb.png'), rgb_bgr)
                # seg
                mask_ignore = (seg_gt[0] == test_loader.dataset.ignore_index).cpu().numpy() # (H, W)
                s_numpy = pred_seg_max[0].cpu().numpy().astype(np.uint8)                     # (H, W)
                s_numpy[mask_ignore] = test_loader.dataset.ignore_index
                h, w = s_numpy.shape
                s_vis = np.zeros((h, w, 3), dtype=np.uint8)
                for tid, color in trainID2color.items():
                    s_vis[s_numpy == tid] = color
                s_vis = cv2.cvtColor(s_vis, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(result_dir, f'{filename}_seg.png'), s_vis)
                # depth
                d_numpy = pred_depth[0].cpu().numpy()
                d_vis = (d_numpy - dmin) / (dmax - dmin)
                d_vis = (np.clip(d_vis, 0, 1) * 255).astype(np.uint8)
                d_vis = cv2.applyColorMap(d_vis, cv2.COLORMAP_MAGMA)
                cv2.imwrite(os.path.join(result_dir, f'{filename}_depth.png'), d_vis)
                # boundary
                if pred_boundary is not None:
                    b_numpy = torch.sigmoid(pred_boundary[0]).cpu().numpy()
                    b_vis = (b_numpy * 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(result_dir, f'{filename}_bound.png'), b_vis)
                # normals
                if pred_normals is not None:
                    n_numpy = pred_normals[0].cpu().numpy()
                    n_vis = ((n_numpy.transpose(1, 2, 0) + 1.0) / 2.0 * 255.0).astype(np.uint8)
                    n_vis = cv2.cvtColor(n_vis, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(result_dir, f'{filename}_normal.png'), n_vis)
                # seg gt
                seg_gt_numpy = seg_gt[0].cpu().numpy().astype(np.uint8)
                s_gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
                for tid, color in trainID2color.items():
                    s_gt_vis[seg_gt_numpy == tid] = color
                s_gt_vis = cv2.cvtColor(s_gt_vis, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(result_dir, f'{filename}_seg_gt.png'), s_gt_vis)
                # depth gt
                d_gt_numpy = depth_gt[0].cpu().numpy()
                d_gt_vis = (d_gt_numpy - dmin) / (dmax - dmin)
                d_gt_vis = (np.clip(d_gt_vis, 0, 1) * 255).astype(np.uint8)
                d_gt_vis = cv2.applyColorMap(d_gt_vis, cv2.COLORMAP_MAGMA)
                cv2.imwrite(os.path.join(result_dir, f'{filename}_depth_gt.png'), d_gt_vis)
                # boundary gt
                if pred_boundary is not None:
                    b_gt_numpy = boundary_gt[0].cpu().numpy()
                    b_gt_vis = (b_gt_numpy * 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(result_dir, f'{filename}_bound_gt.png'), b_gt_vis)
                # normals gt
                if normals_gt is not None:
                    n_gt_numpy = normals_gt[0].cpu().numpy().transpose(1, 2, 0)
                    n_gt_vis = np.clip((n_gt_numpy + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
                    n_gt_vis = cv2.cvtColor(n_gt_vis, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(result_dir, f'{filename}_normal_gt.png'), n_gt_vis)
        iou_per_class = seg_metric.compute()
        if accelerator.is_main_process:
            # Final Aggregation of Metrics
            results = {}
            # depth
            results['d1'] = depth_metric['d1'].avg
            results['rmse'] = depth_metric['rmse'].avg
            # seg
            mIoU = torch.nanmean(iou_per_class).item() * 100.0
            results['mIoU'] = mIoU
            # JSP (Joint Performance Score)
            normalized_metrics = []
            # seg
            normalized_metrics.append(results['mIoU'] / 100.0)
            # depth
            normalized_metrics.append(max(0, 1.0 - (results['rmse'] / (dmax - dmin))))
            # JPS
            results['JPS'] = sum(normalized_metrics) / len(normalized_metrics)
            # Logging
            # console
            print_lines = ['\n[Test Result]']
            print_lines.append(f"JPS : {results['JPS']:.4f}")
            print_lines.append(f"mIoU: {results['mIoU']:.4f}[%]")
            print_lines.append(f"RMSE: {results['rmse']:.4f}[m]")
            print_lines.append(f"d1  : {results['d1']:.4f}")
            log_str = ' '.join(print_lines)
            print_colored(log_str, 'bright_green')
            # txt
            with open(log_txt, 'a') as f:
                f.write(log_str + '\n')
                f.write(log.display_result(results))
                f.write('\n')

if __name__ == '__main__':
    main()
