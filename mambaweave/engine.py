# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Training and dataset-level evaluation for MambaWeave."""

import math
from collections import defaultdict

import torch

from mambaweave.data import LineEvaluator
from mambaweave.util import misc as utils


def _to_device(targets, device):
    return [{k: v.to(device) for k, v in target.items()} for target in targets]


def train_one_epoch(model, criterion, data_loader, optimizer, device, epoch,
                    scaler, max_norm=0, warmup=None, amp=False):
    model.train()
    criterion.train()
    totals = defaultdict(float)
    if len(data_loader) == 0:
        raise ValueError('No complete training batch. Check the dataset and batch_size_train.')

    for step, (samples, targets) in enumerate(data_loader, 1):
        samples = samples.to(device)
        targets = _to_device(targets, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=amp):
            outputs = model(samples, targets)
            losses = criterion(outputs, targets)
            total_loss = sum(losses.values())

        reduced = utils.reduce_dict(losses)
        value = sum(reduced.values()).item()
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}: {reduced}')

        scaler.scale(total_loss).backward()
        if max_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()
        if warmup is not None and not warmup.finished():
            warmup.step()

        totals['loss'] += value
        for key, loss in reduced.items():
            totals[key] += loss.item()
        lr = optimizer.param_groups[0]['lr']
        if utils.is_main_process() and (step == 1 or step % 100 == 0 or step == len(data_loader)):
            print(f'Epoch {epoch} [{step}/{len(data_loader)}] loss {value:.4f} lr {lr:.6g}')

    return {**{k: v / len(data_loader) for k, v in totals.items()}, 'lr': lr}


@torch.no_grad()
def evaluate(model, data_loader, device, amp=False):
    """Evaluate one complete validation set for a global confidence ranking."""
    model.eval()
    evaluator = LineEvaluator()
    for samples, targets in data_loader:
        with torch.amp.autocast(device.type, enabled=amp):
            outputs = model(samples.to(device))
        # Compute endpoint distances and score ordering in float32.
        outputs['pred_lines'] = outputs['pred_lines'].float()
        outputs['pred_logits'] = outputs['pred_logits'].float()
        evaluator.update(outputs, _to_device(targets, device))
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator.get_results_dict()
