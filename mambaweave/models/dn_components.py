# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# DN-DETR
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]


import torch
from .linea_utils import inverse_sigmoid

def prepare_for_cdn(dn_args, training, num_queries, num_classes, hidden_dim, label_enc):
    """Prepare LINEA's noisy query groups and their self-attention mask."""
    if training:
        targets, dn_number, label_noise_ratio, box_noise_scale = dn_args
        # positive and negative dn queries
        dn_number = dn_number * 2
        batch_size = len(targets)
        known_num = [len(t['labels']) for t in targets]

        if int(max(known_num)) == 0:
            dn_number = 1
        else:
            if dn_number >= 100:
                dn_number = dn_number // (int(max(known_num) * 2))
            elif dn_number < 1:
                dn_number = 1
        if dn_number == 0:
            dn_number = 1

        labels = torch.cat([t['labels'] for t in targets])
        lines = torch.cat([t['lines'] for t in targets])
        batch_idx = torch.cat([torch.full_like(t['labels'].long(), i) for i, t in enumerate(targets)])

        known_labels = labels.repeat(2 * dn_number, 1).view(-1)
        known_bid = batch_idx.repeat(2 * dn_number, 1).view(-1)
        known_lines = lines.repeat(2 * dn_number, 1)

        known_labels_expanded = known_labels.clone()

        if label_noise_ratio > 0:
            p = torch.rand_like(known_labels_expanded.float())
            chosen_indice = torch.nonzero(p < (label_noise_ratio * 0.5)).view(-1)  # half of bbox prob
            new_label = torch.randint_like(chosen_indice, 0, num_classes)  # randomly put a new one here
            known_labels_expanded.scatter_(0, chosen_indice, new_label)

        single_pad = int(max(known_num))

        pad_size = int(single_pad * 2 * dn_number)
        positive_idx = torch.arange(len(lines), device=lines.device).unsqueeze(0).repeat(dn_number, 1)
        positive_idx += (torch.arange(dn_number, device=lines.device) * len(lines) * 2).unsqueeze(1)
        positive_idx = positive_idx.flatten()
        negative_idx = positive_idx + len(lines)


        known_lines_ = known_lines.clone()
        known_lines_[:, :2] = (known_lines[:, :2] - known_lines[:, 2:]) / 2
        known_lines_[:, 2:] = (known_lines[:, :2] + known_lines[:, 2:]) / 2

        centers = torch.zeros_like(known_lines)
        centers[:, :2] = (known_lines_[:, :2] + known_lines_[:, 2:]) / 2
        centers[:, 2:] = (known_lines_[:, :2] + known_lines_[:, 2:]) / 2

        # Noisy length
        diff = torch.zeros_like(known_lines)
        diff[:, :2] = (known_lines[:, 2:] -  known_lines[:, :2]) / 2
        diff[:, 2:] = (known_lines[:, 2:] -  known_lines[:, :2]) / 2

        rand_sign = torch.randint(low=0, high=2, size=(known_lines.shape[0], 2), dtype=torch.float32, device=known_lines.device) * 2.0 - 1.0
        rand_part = torch.rand(size=(known_lines.shape[0], 2), device=known_lines.device)
        rand_part[negative_idx] += 1.2
        rand_part *= rand_sign

        known_lines_ = centers + torch.mul(rand_part.repeat_interleave(2, 1),
                                              diff) * box_noise_scale

        known_lines_expand = known_lines_.clamp(min=0.0, max=1.0)

        # order: top point > bottom point
        #        if same y coordinate, right point > left point

        idx = torch.logical_or(known_lines_expand[..., 0] > known_lines_expand[..., 2],
                torch.logical_or(
                known_lines_expand[..., 0] == known_lines_expand[..., 2],
                known_lines_expand[..., 1] < known_lines_expand[..., 3]
                )
            )

        known_lines_expand[idx] = known_lines_expand[idx][:, [2, 3, 0, 1]]

        m = known_labels_expanded.long()
        input_label_embed = label_enc(m)
        input_lines_embed = inverse_sigmoid(known_lines_expand)

        input_query_label = input_label_embed.new_zeros(batch_size, pad_size, hidden_dim)
        input_query_lines = input_lines_embed.new_zeros(batch_size, pad_size, 4)

        positions = torch.cat([torch.arange(n, device=lines.device) for n in known_num])
        offsets = torch.arange(2 * dn_number, device=lines.device)[:, None] * single_pad
        map_known_indice = (positions + offsets).flatten()

        if len(known_bid):
            input_query_label[(known_bid.long(), map_known_indice)] = input_label_embed
            input_query_lines[(known_bid.long(), map_known_indice)] = input_lines_embed

        tgt_size = pad_size + num_queries
        attn_mask = torch.zeros(tgt_size, tgt_size, dtype=torch.bool, device=lines.device)
        # match query cannot see the reconstruct
        attn_mask[pad_size:, :pad_size] = True
        # reconstruct cannot see each other
        for i in range(dn_number):
            start = single_pad * 2 * i
            stop = start + single_pad * 2
            attn_mask[start:stop, stop:pad_size] = True
            attn_mask[start:stop, :start] = True

        dn_meta = {
            'pad_size': pad_size,
            'num_dn_group': dn_number,
        }
    else:

        input_query_label = None
        input_query_lines = None
        attn_mask = None
        dn_meta = None

    return input_query_label, input_query_lines, attn_mask, dn_meta
