import os
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import DepthCompletionDataset
from models import GlobalStage, GlobalStageGNN, DepthCompletion
from utils import (
    DepthEtas,
    PostProcessGlobalBase,
    create_directory,
    get_args,
    set_seed,
    showCurve,
)


class DepthCompletionPreprocessor(PostProcessGlobalBase):
    """Turns global-stage outputs into sparse depth maps and confidences."""

    def __init__(self, args, depthCal, device, mask_mode):
        super().__init__(args, device)
        self.depthCal = depthCal
        self.mask_mode = mask_mode

    def forward(self, est):
        batch_size = est.shape[0]
        if batch_size != self.batch_size:
            self.batch_size = batch_size
        est = est.permute(0, 2, 1).contiguous().view(batch_size, 12, self.H_patches, self.W_patches)
        xy_angles = est[:, :8, :, :]
        etas = self.params2etas(est[:, 8:, :, :])
        dists = self.params2dists(xy_angles)
        if self.mask_mode == 'wedge':
            mask = (dists[:, 0, ...] > 0).to(torch.int32)
            mask_tmp = (dists[:, 1, ...] > 0).to(torch.int32) * 2
            depth_mask = torch.where(mask_tmp == 2, mask_tmp, mask)
        else:
            mask = (self.normalized_gaussian(dists[:, 0, ...]) > 0.5).to(torch.int32)
            mask_tmp = (self.normalized_gaussian(dists[:, 1, ...]) > 0.5).to(torch.int32) * 2
            depth_mask = torch.where((mask_tmp == 2) | (dists[:, 1, ...] >= 0), mask_tmp, mask)
        depth_1 = self.depthCal.etas2depth(etas[:, 0, ...], etas[:, 2, ...])
        depth_2 = self.depthCal.etas2depth(etas[:, 1, ...], etas[:, 3, ...])
        zeros = torch.zeros_like(depth_mask, dtype=depth_1.dtype)
        depth_map = torch.where(
            depth_mask == 1,
            depth_1.unsqueeze(1).unsqueeze(1),
            torch.where(depth_mask == 2, depth_2.unsqueeze(1).unsqueeze(1), zeros),
        )
        global_depth, confidence = self.local2global_depth(depth_map, depth_mask)
        return global_depth, confidence


def load_state(path, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Weight file not found: {path}')
    try:
        state = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(path, map_location=device)
    return state


def build_global_model(args, device, max_len):
    if args.global_type == 'gnn':
        model = GlobalStageGNN(
            max_len=max_len,
            stride=args.stride,
            in_parameter_size=args.input_size,
            out_parameter_size=args.output_size,
            device=device,
        )
    else:
        model = GlobalStage(
            max_len=max_len,
            stride=args.stride,
            in_parameter_size=args.input_size,
            out_parameter_size=args.output_size,
            device=device,
        )
    state = load_state(args.global_weights, device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def infer_sparse_depth(global_model, preprocessor, params, args):
    with torch.no_grad():
        seq = params.permute(0, 2, 1, 3).contiguous().flatten(2, 3)
        est = global_model(seq)
        depth_map, confidence = preprocessor(est)
        mask = confidence > args.confidence_threshold
        sparse_depth = torch.where(mask, depth_map, torch.zeros_like(depth_map))
        sparse_conf = torch.where(mask, confidence, torch.zeros_like(confidence))
    return sparse_depth, sparse_conf


def compute_loss(pred, target, confidence, args):
    mask = (target > args.min_depth).to(pred.dtype)
    if args.loss_type == 'l1':
        per_pixel = torch.abs(pred - target)
    elif args.loss_type == 'smooth_l1':
        per_pixel = F.smooth_l1_loss(pred, target, beta=args.smooth_l1_beta, reduction='none')
    else:
        per_pixel = (pred - target) ** 2
    per_pixel = per_pixel * mask
    if args.use_confidence_weights:
        weights = torch.where(mask > 0, confidence, torch.zeros_like(confidence))
        weights = torch.maximum(weights, torch.full_like(weights, args.confidence_floor))
        per_pixel = per_pixel * weights
        denom = (weights * mask).sum().clamp(min=1.0)
    else:
        denom = mask.sum().clamp(min=1.0)
    loss = per_pixel.sum() / denom
    return loss


def compute_rmse(pred, target, min_depth):
    mask = (target > min_depth).to(pred.dtype)
    diff = (pred - target) ** 2 * mask
    denom = mask.sum().clamp(min=1.0)
    return torch.sqrt(diff.sum() / denom)


def train_one_epoch(model, optimizer, train_loader, global_model, preprocessor, args):
    model.train()
    running = 0.0
    for params, depth_gt in tqdm(train_loader, desc='Train', leave=False):
        sparse_depth, confidence = infer_sparse_depth(global_model, preprocessor, params, args)
        output = model(sparse_depth.unsqueeze(1)).squeeze(1)
        loss = compute_loss(output, depth_gt, confidence, args)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running += loss.item()
    return running / max(len(train_loader), 1)


def evaluate(model, val_loader, global_model, preprocessor, args):
    model.eval()
    total_loss = 0.0
    total_rmse = 0.0
    batches = 0
    with torch.no_grad():
        for params, depth_gt in tqdm(val_loader, desc='Val', leave=False):
            sparse_depth, confidence = infer_sparse_depth(global_model, preprocessor, params, args)
            output = model(sparse_depth.unsqueeze(1)).squeeze(1)
            loss = compute_loss(output, depth_gt, confidence, args)
            rmse = compute_rmse(output, depth_gt, args.min_depth)
            total_loss += loss.item()
            total_rmse += rmse.item()
            batches += 1
    denom = max(batches, 1)
    return total_loss / denom, total_rmse / denom


def save_checkpoint(path, epoch, model, optimizer, scheduler, best_val_loss, best_epoch, train_hist, val_hist, rmse_hist):
    torch.save(
        {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'train_history': train_hist.tolist(),
            'val_history': val_hist.tolist(),
            'val_rmse_history': rmse_hist.tolist(),
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    start_epoch = ckpt.get('epoch', 0)
    best_val = ckpt.get('best_val_loss', float('inf'))
    best_epoch = ckpt.get('best_epoch', 0)
    train_hist = np.array(ckpt.get('train_history', []), dtype=float)
    val_hist = np.array(ckpt.get('val_history', []), dtype=float)
    rmse_hist = np.array(ckpt.get('val_rmse_history', []), dtype=float)
    return start_epoch, best_val, best_epoch, train_hist, val_hist, rmse_hist


def main():
    args = get_args('depth_completion_train')
    set_seed(args.seed, deterministic=args.deterministic)
    create_directory(args.log_path, overwrite=False)
    create_directory(args.model_path, overwrite=False)

    device = torch.device(args.cuda)

    train_dataset = DepthCompletionDataset(device, data_path=args.data_path, train=True)
    val_dataset = DepthCompletionDataset(device, data_path=args.data_path, train=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    H_patches = int(np.floor((args.img_size[0] - args.R) / args.stride) + 1)
    W_patches = int(np.floor((args.img_size[1] - args.R) / args.stride) + 1)
    max_len = max(H_patches, W_patches)

    global_model = build_global_model(args, device, max_len)
    depth_model = DepthCompletion(n_channels=1, n_classes=1, bilinear=False).to(device)

    optimizer = torch.optim.AdamW(depth_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        min_lr=args.scheduler_min_lr,
    )

    depthCal = DepthEtas(args, device)
    mask_mode = 'wedge' if args.sparsify_mode == 'wedge' else 'gaussian'
    preprocessor = DepthCompletionPreprocessor(args, depthCal, device, mask_mode)

    train_hist = np.zeros(args.epoch_num, dtype=float)
    val_hist = np.zeros(args.epoch_num, dtype=float)
    rmse_hist = np.zeros(args.epoch_num, dtype=float)
    best_val = float('inf')
    best_epoch = 0
    start_epoch = 0

    checkpoint_path = os.path.join(args.model_path, 'checkpoint_depth_completion.pth')
    if args.resume and os.path.isfile(checkpoint_path):
        start_epoch, best_val, best_epoch, stored_train, stored_val, stored_rmse = load_checkpoint(
            checkpoint_path, depth_model, optimizer, scheduler, device
        )
        if stored_train.size > 0:
            upto = min(len(stored_train), args.epoch_num)
            train_hist[:upto] = stored_train[:upto]
        if stored_val.size > 0:
            upto = min(len(stored_val), args.epoch_num)
            val_hist[:upto] = stored_val[:upto]
        if stored_rmse.size > 0:
            upto = min(len(stored_rmse), args.epoch_num)
            rmse_hist[:upto] = stored_rmse[:upto]
        print(f'Resumed from checkpoint at epoch {start_epoch}.')

    log_mode = 'at' if start_epoch > 0 else 'wt'
    log_file = open(f'{args.log_path}/exp_depth_completion_training.txt', log_mode)
    if start_epoch == 0:
        print('Arguments:', file=log_file)
        for arg in vars(args):
            print(f'{arg:<25}: {getattr(args, arg)}', file=log_file)
        print('\nTraining:', file=log_file)
        print(f'{"Epoch":<10} {"TrainLoss":<15} {"ValLoss":<15} {"ValRMSE":<15} {"LR"}', file=log_file)
    else:
        print('\nResumed Training:', file=log_file)

    for epoch in tqdm(range(start_epoch, args.epoch_num)):
        train_loss = train_one_epoch(depth_model, optimizer, train_loader, global_model, preprocessor, args)
        val_loss, val_rmse = evaluate(depth_model, val_loader, global_model, preprocessor, args)
        train_hist[epoch] = train_loss
        val_hist[epoch] = val_loss
        rmse_hist[epoch] = val_rmse
        if epoch >= args.scheduler_warmup:
            scheduler.step(val_loss)
        print(
            f'{epoch+1:<10} {train_loss:<15.6f} {val_loss:<15.6f} {val_rmse:<15.6f} {optimizer.param_groups[0]["lr"]:.4e}',
            file=log_file,
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(depth_model.state_dict(), f'{args.model_path}/pretrained_depth_completion_pp.pth')
        if ((epoch + 1) % args.checkpoint_interval == 0) or (epoch + 1 == args.epoch_num):
            save_checkpoint(
                checkpoint_path,
                epoch + 1,
                depth_model,
                optimizer,
                scheduler,
                best_val,
                best_epoch,
                train_hist,
                val_hist,
                rmse_hist,
            )

    print(f'\n-- Best epoch: {best_epoch + 1}, val loss: {best_val:.6f}', file=log_file)
    log_file.close()

    np.save(f'{args.log_path}/loss_curve_depth_completion_train.npy', train_hist)
    np.save(f'{args.log_path}/loss_curve_depth_completion_val.npy', val_hist)
    np.save(f'{args.log_path}/rmse_curve_depth_completion_val.npy', rmse_hist)
    showCurve(args, val_hist, 'loss_curve_depth_completion_val')


if __name__ == '__main__':
    main()
