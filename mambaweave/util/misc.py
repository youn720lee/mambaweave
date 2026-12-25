# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Distributed training helpers adapted from DETR and LINEA for torchrun."""

import os

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def get_world_size():
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank():
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def is_main_process():
    return get_rank() == 0


def init_distributed_mode(args):
    """Bind each torchrun worker to its local device before creating the group."""
    args.world_size = int(os.environ.get('WORLD_SIZE', args.world_size))
    args.distributed = args.world_size > 1
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable. Use --device cpu or install a CUDA build of PyTorch.')
    if not args.distributed:
        if device.type == 'cuda' and device.index is not None:
            torch.cuda.set_device(device)
        return device

    if 'RANK' not in os.environ or 'LOCAL_RANK' not in os.environ:
        raise ValueError('Launch distributed training with torchrun --nproc-per-node=...')
    args.local_rank = int(os.environ['LOCAL_RANK'])
    args.rank = int(os.environ['RANK'])
    if device.type == 'cuda':
        device = torch.device('cuda', args.local_rank)
        torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl' if device.type == 'cuda' else 'gloo')
    return device


@torch.no_grad()
def reduce_dict(values):
    """Mean of the same loss keys across all workers, for logging only."""
    if get_world_size() == 1:
        return {name: value.detach() for name, value in values.items()}
    keys = sorted(values)
    reduced = torch.stack([values[k] for k in keys])
    dist.all_reduce(reduced)
    return dict(zip(keys, reduced / get_world_size()))
