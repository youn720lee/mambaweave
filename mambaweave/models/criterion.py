# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
import torch
import torch.nn as nn
import torch.nn.functional as F

from mambaweave.util.misc import get_world_size, is_dist_avail_and_initialized

from .linea_utils import sigmoid_focal_loss
from .matcher import build_matcher


class LINEACriterion(nn.Module):
    """Hungarian matching, focal classification and endpoint regression (Eq. 14)."""

    def __init__(self, num_classes, matcher, weight_dict, focal_alpha, losses):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha

    def loss_labels(self, outputs, targets, indices, num_boxes):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:,:,:-1]

        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_logits': loss_ce}

        return losses

    def loss_lines(self, outputs, targets, indices, num_boxes):
        """L1 loss on matched pairs of normalized [x1, y1, x2, y2] endpoints."""
        assert 'pred_lines' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_lines = outputs['pred_lines'][idx]
        target_lines = torch.cat([t['lines'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_line = F.l1_loss(src_lines, target_lines, reduction='none')

        losses = {}
        losses['loss_line'] = loss_line.sum() / num_boxes

        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'lines': self.loss_lines,
        }
        if loss not in loss_map:
            raise ValueError(f"Unsupported loss {loss!r}")
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def _detection_losses(self, outputs, targets, indices, count, suffix=""):
        losses = {}
        for loss in self.losses:
            terms = self.get_loss(loss, outputs, targets, indices, count)
            for key, value in terms.items():
                if key in self.weight_dict:
                    losses[key + suffix] = value * self.weight_dict[key]
        return losses

    def forward(self, outputs, targets, return_indices=False):
        """Compute detection and regularization terms, or return final match indices."""
        device = outputs['pred_logits'].device
        indices = self.matcher(outputs, targets)
        if return_indices:
            return indices

        # Normalize across workers, including images with no annotations.
        count = sum(len(t["labels"]) for t in targets)
        count = torch.tensor(count, dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(count)
        count = torch.clamp(count / get_world_size(), min=1).item()
        losses = self._detection_losses(outputs, targets, indices, count)

        # Eq. (14). The model has already averaged over scales or decoder layers.
        # These terms belong to the whole model, not to each matching problem.
        for name in ('loss_ortho', 'loss_recon', 'loss_balance'):
            if name in outputs:
                losses[name] = self.weight_dict[name] * outputs[name]

        # Match each intermediate prediction separately.
        for i, aux in enumerate(outputs.get("aux_outputs", ())):
            losses.update(self._detection_losses(
                aux, targets, self.matcher(aux, targets), count, f"_{i}"))
        if "aux_interm_outputs" in outputs:
            enc = outputs["aux_interm_outputs"]
            losses.update(self._detection_losses(
                enc, targets, self.matcher(enc, targets), count, "_interm"))

        # Only the LINEA baseline uses denoising queries.
        dn_meta = outputs.get("dn_meta")
        # Empty annotation batches have no DN queries to average over.
        if self.training and dn_meta and dn_meta["pad_size"] and "aux_denoise" in outputs:
            groups = dn_meta["num_dn_group"]
            group_size = dn_meta["pad_size"] // groups
            offsets = torch.arange(groups, device=device)[:, None] * group_size
            matches = []
            for target in targets:
                rows = torch.arange(len(target["labels"]), device=device)
                matches.append(((rows + offsets).flatten(), rows.repeat(groups)))
            for i, aux in enumerate(outputs["aux_denoise"]["aux_outputs"]):
                losses.update(self._detection_losses(
                    aux, targets, matches, count * groups, f"_dn_{i}"))

        return dict(sorted(losses.items()))


def build_criterion(args):
    if args.criterion_type != 'default':
        raise ValueError(f"Unsupported criterion {args.criterion_type!r}")
    return LINEACriterion(
        args.num_classes, matcher=build_matcher(args), weight_dict=args.weight_dict,
        focal_alpha=args.focal_alpha, losses=args.losses,
    )
