# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modules to compute the matching cost and solve the corresponding LSAP.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------


import torch
from torch import nn
from scipy.optimize import linear_sum_assignment


class HungarianMatcher(nn.Module):
    """Match each target to a unique prediction using focal and endpoint costs."""

    def __init__(self, cost_class: float = 1, cost_bbox: float = 1, focal_alpha = 0.25):
        super().__init__()
        self.cost_class = cost_class
        self.cost_line = cost_bbox
        assert cost_class != 0 or cost_bbox != 0, "all costs cant be 0"

        self.focal_alpha = focal_alpha

    def _costs(self, outputs, targets):
        """Compute the cost matrix in float32 even under mixed precision."""
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # We flatten to compute the cost matrices in a batch
        # In fp16 the epsilon in log(1 - p + 1e-8) underflows for saturated logits.
        out_prob = outputs["pred_logits"].flatten(0, 1).float().sigmoid()
        out_line = outputs["pred_lines"].flatten(0, 1).float()  # [batch_size * num_queries, 4]

        # Also concat the target labels and lines
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_line = torch.cat([v["lines"] for v in targets]).float()

        # Compute the classification cost.
        alpha = self.focal_alpha
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

        # Compute the L1 cost between endpoint pairs
        cost_line = torch.cdist(out_line, tgt_line, p=1)

        # Final cost matrix
        C = self.cost_line * cost_line + self.cost_class * cost_class
        sizes = [len(v["lines"]) for v in targets]
        return C.view(bs, num_queries, -1), sizes

    @torch.no_grad()
    def forward(self, outputs, targets):
        costs, sizes = self._costs(outputs, targets)
        matches = []
        for i, part in enumerate(costs.cpu().split(sizes, dim=-1)):
            rows, cols = linear_sum_assignment(part[i])
            matches.append((torch.as_tensor(rows), torch.as_tensor(cols)))
        return matches


class SimpleMinsumMatcher(HungarianMatcher):
    """LINEA option for selecting the lowest-cost prediction per target."""

    @torch.no_grad()
    def forward(self, outputs, targets):
        costs, sizes = self._costs(outputs, targets)
        return [(part[i].argmin(dim=0), torch.arange(sizes[i], device=costs.device))
                for i, part in enumerate(costs.split(sizes, dim=-1))]


def build_matcher(args):
    matchers = {cls.__name__: cls for cls in (HungarianMatcher, SimpleMinsumMatcher)}
    if args.matcher_type not in matchers:
        raise ValueError(f"Unknown matcher {args.matcher_type!r}")
    return matchers[args.matcher_type](
        cost_class=args.set_cost_class, cost_bbox=args.set_cost_lines, focal_alpha=args.focal_alpha,
    )
