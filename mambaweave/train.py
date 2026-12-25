# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
# Copyright (c) 2022 IDEA. All Rights Reserved.
"""Train and evaluate MambaWeave on COCO-style line annotations."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from mambaweave.data import BatchImageCollateFunction, build_dataset
from mambaweave.engine import evaluate, train_one_epoch
from mambaweave.api import config_path
from mambaweave.models import build_criterion, build_linea
from mambaweave.util import misc as utils
from mambaweave.util.get_param_dicts import get_optim_params
from mambaweave.util.slconfig import DictAction, SLConfig
from mambaweave.warmup import LinearWarmup


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config_file', required=True, help='n, s, m, l or a trusted .py config')
    parser.add_argument('--options', nargs='+', action=DictAction, metavar='KEY=VALUE',
                        help='override config settings, e.g. epochs=1 pretrained=False')
    parser.add_argument('--coco_path', default='data/wireframe_processed')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='training checkpoint or model state dict')
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--eval', action='store_true', help='evaluate --resume on the validation set')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--val_interval', default=1, type=int, help='validate every N epochs')
    parser.add_argument('--amp', action='store_true', help='use mixed precision on CUDA')
    parser.add_argument('--find_unused_params', action='store_true')
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--local_rank', '--local-rank', default=0, type=int)
    return parser


def configure(args):
    if args.eval and not args.resume:
        raise ValueError('--eval requires --resume with trained weights')
    if args.val_interval < 1:
        raise ValueError('--val_interval must be positive')
    if args.amp and torch.device(args.device).type != 'cuda':
        raise ValueError('--amp requires CUDA. Omit --amp for CPU training.')
    name = args.config_file
    path = config_path(name) if name.lower() in ('n', 's', 'm', 'l') else name
    cfg = SLConfig.fromfile(path)
    if args.options:
        cfg.merge_from_dict(args.options)
    conflicts = vars(args).keys() & cfg.keys()
    if conflicts:
        raise ValueError(f'Pass CLI arguments directly instead of through the config: {sorted(conflicts)}')
    vars(args).update(cfg)
    if args.resume:
        args.pretrained = False
    if isinstance(args.eval_spatial_size, int):
        args.eval_spatial_size = (args.eval_spatial_size,) * 2
    if args.eval_spatial_size[0] != args.eval_spatial_size[1]:
        raise ValueError('Only square input shapes are supported')


def validation_loader(args):
    return DataLoader(build_dataset(image_set='val', args=args), args.batch_size_val,
                      collate_fn=BatchImageCollateFunction(), num_workers=args.num_workers)


def evaluate_checkpoint(model, device, args):
    """Write one results file or evaluate the clean and five corrupted sets."""
    corruption = getattr(args, 'corruption', None)
    suite = corruption == 'all'
    if suite:
        from mambaweave.tools.corruption import CORRUPTIONS
        from mambaweave.tools.summarize_robustness import mean_corrupted_sap10
        conditions = (None, *CORRUPTIONS)
    else:
        conditions = (corruption,)

    root = Path(args.output_dir)
    scores = {}
    for condition in conditions:
        options = argparse.Namespace(**vars(args))
        options.corruption = condition
        label = f"{condition}_sev{getattr(args, 'severity', 3)}" if condition else 'clean'
        output_dir = root / label if suite else root
        print(f'Evaluating {label}')
        metrics = evaluate(model, validation_loader(options), device, amp=args.amp)
        if args.output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / 'results.json').write_text(json.dumps(metrics, indent=2) + '\n')
        if not suite:
            return metrics
        scores[condition or 'clean'] = metrics['sap10']

    scores['avg_c'] = mean_corrupted_sap10(scores)
    scores['drop'] = scores['clean'] - scores['avg_c']
    if args.output_dir:
        (root / 'summary.json').write_text(json.dumps(scores, indent=2) + '\n')
    print(f"Clean {scores['clean']:.2f}  Avg.C {scores['avg_c']:.2f}  Drop {scores['drop']:.2f}")
    return scores


def train(model, checkpoint, device, args):
    criterion = build_criterion(args).to(device)
    params = get_optim_params(args.model_parameters, model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=args.betas, weight_decay=args.weight_decay)
    drops = args.lr_drop_list
    milestones = [drops] if isinstance(drops, int) else drops
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    warmup = LinearWarmup(scheduler, args.warmup_iters) if args.use_warmup else None
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    if 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['lr_scheduler'])
        if warmup and checkpoint.get('warmup_scheduler'):
            warmup.load_state_dict(checkpoint['warmup_scheduler'])
        if args.amp and checkpoint.get('scaler'):
            scaler.load_state_dict(checkpoint['scaler'])
        args.start_epoch = checkpoint['epoch'] + 1
    checkpoint.clear()

    training_model = model
    if args.distributed:
        # A hard-routed layer can leave one expert unused on a worker.
        routed = getattr(args, 'paper_decoder', None) in ('mome', 'moe')
        training_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == 'cuda' else None,
            find_unused_parameters=args.find_unused_params or routed)

    dataset = build_dataset(image_set='train', args=args)
    sampler = DistributedSampler(dataset, seed=args.seed) if args.distributed else None
    collate = BatchImageCollateFunction(
        base_size=args.eval_spatial_size[0],
        base_size_repeat=None if getattr(args, 'single_scale', False) else 3)
    loader = DataLoader(dataset, args.batch_size_train, sampler=sampler, shuffle=sampler is None,
                        drop_last=True, collate_fn=collate, num_workers=args.num_workers)
    validation = validation_loader(args) if utils.is_main_process() else None
    output = Path(args.output_dir)
    if utils.is_main_process() and args.output_dir:
        output.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.start_epoch, args.epochs):
        start = time.monotonic()
        if sampler is not None:
            sampler.set_epoch(epoch)
        stats = train_one_epoch(training_model, criterion, loader, optimizer, device, epoch,
                                scaler, args.clip_max_norm, warmup, args.amp)
        if warmup is None or warmup.finished():
            scheduler.step()

        if utils.is_main_process():
            if args.output_dir:
                state = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': scheduler.state_dict(),
                    'warmup_scheduler': warmup.state_dict() if warmup else None,
                    'scaler': scaler.state_dict(),
                    'epoch': epoch,
                    'args': vars(args),
                }
                # Preserve the previous checkpoint if the new write is interrupted.
                partial = output / 'checkpoint.pth.tmp'
                torch.save(state, partial)
                partial.replace(output / 'checkpoint.pth')
                if args.save_checkpoint_interval and (epoch + 1) % args.save_checkpoint_interval == 0:
                    torch.save(state, output / f'checkpoint{epoch:04}.pth')

            # Use the unwrapped model and the entire set. Shard averages are invalid for AP.
            record = {'epoch': epoch, **{f'train_{k}': v for k, v in stats.items()}}
            if (epoch + 1) % args.val_interval == 0:
                results = evaluate(model, validation, device, amp=args.amp)
                record.update({f'test_{k}': v for k, v in results.items()})
            record['seconds'] = time.monotonic() - start
            if args.output_dir:
                with (output / 'log.txt').open('a', encoding='utf-8') as log:
                    log.write(json.dumps(record) + '\n')
        if args.distributed:
            dist.barrier()


def main(args):
    configure(args)
    device = utils.init_distributed_mode(args)
    try:
        if args.eval and not utils.is_main_process():
            return
        seed = args.seed + utils.get_rank()
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        model, _ = build_linea(args)
        checkpoint = {}
        if args.resume:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
            model.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
        model.to(device)
        if args.eval:
            return evaluate_checkpoint(model, device, args)
        train(model, checkpoint, device, args)
    finally:
        if args.distributed:
            dist.destroy_process_group()


if __name__ == '__main__':
    main(get_args_parser().parse_args())
