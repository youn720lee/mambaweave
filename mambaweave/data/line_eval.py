# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
import torch

__all__ = ['LineEvaluator']


class LineEvaluator:
    """Structural metrics on the LINEA 128 x 128 grid and length bins in input pixels."""

    def __init__(self):
        self.spa_metrics = {'sap5': 5, 'sap10': 10, 'sap15': 15}
        self.cleanup()

    def cleanup(self):
        self.n_gt = []
        self.tp = {k: [] for k in self.spa_metrics}
        self.fp = {k: [] for k in self.spa_metrics}
        self.scores = []
        self.gt_groups = []
        self.pred_groups = []
        self.routes = []
        self.length_results = {}

    def prepare(self, lines, scores=None, routing=None):
        lines = lines.float().unflatten(-1, (2, 2)).flip([-1])

        if scores is not None:
            scores = scores[..., 0].float().sigmoid()
            scores_idx = torch.argsort(scores, descending=True, dim=-1, stable=True)
            scores = torch.gather(scores, 1, scores_idx)
            lines = torch.gather(lines, 1, scores_idx[:, :, None, None].expand_as(lines))
            if routing is not None:
                return lines * 128., scores, routing.argmax(-1).gather(1, scores_idx)
            return lines * 128., scores

        return lines * 128.

    def compute_distances(self, pred_lines, gt_lines):
        if not len(gt_lines):
            return (pred_lines.new_full((len(pred_lines),), float('inf')),
                    pred_lines.new_zeros((len(pred_lines),), dtype=torch.long))
        dist = ((pred_lines[:, None, :, None] - gt_lines[:, None]) ** 2).sum(-1)
        dist = torch.minimum(
            dist[:, :, 0, 0] + dist[:, :, 1, 1],
            dist[:, :, 0, 1] + dist[:, :, 1, 0]
        )

        dist, choice = torch.min(dist, 1)
        return dist, choice

    def msTPFP(self, distances, choice, threshold, n_gt=None):
        # Keep the first (highest scoring) eligible prediction per GT. A GT
        # index can exceed the number of queries, especially in unit tests.
        if n_gt is None:
            n_gt = int(choice.max()) + 1 if choice.numel() else 0
        rank = torch.arange(len(choice), device=choice.device)
        first = choice.new_full((max(n_gt, 1),), len(choice))
        first.scatter_reduce_(0, choice, torch.where(distances < threshold, rank, len(choice)), 'amin')
        tp = (rank == first[choice]).float()
        return tp, 1. - tp

    @staticmethod
    def _length_group(lines, size):
        # prepare() stores (y, x) and both axes are normalized to 128.
        length = ((lines[:, 1] - lines[:, 0]) * (size / 128.)).norm(dim=-1)
        return (length >= 80.).long() + (length > 160.).long()

    @torch.no_grad()
    def update(self, predictions, ground_truth):
        prepared = self.prepare(predictions['pred_lines'], predictions['pred_logits'],
                                predictions.get('routing'))
        pred_lines, pred_scores = prepared[:2]
        if len(ground_truth) != len(pred_lines):
            raise ValueError('Expected one target per image in the prediction batch')
        if self.scores and bool(self.routes) != (len(prepared) == 3):
            raise ValueError('Routing must be supplied for either all batches or none')
        if len(prepared) == 3:
            self.routes.append(prepared[2].flatten())
        self.scores.append(pred_scores.flatten(0, 1))

        for pred_l, gt in zip(pred_lines, ground_truth):
            gt_l = self.prepare(gt['lines'])
            self.n_gt.append(len(gt_l))

            distances, choices = self.compute_distances(pred_l, gt_l)
            for k, v in self.spa_metrics.items():
                tp, fp = self.msTPFP(distances, choices, v, len(gt_l))
                self.tp[k].append(tp)
                self.fp[k].append(fp)

            size = torch.as_tensor(gt.get('size', (640, 640)), device=gt_l.device)
            gt_groups = self._length_group(gt_l, size)
            pred_groups = self._length_group(pred_l, size)
            # Matched detections (including duplicates) inherit the GT bin.
            # Unmatched false positives count in their predicted length bin.
            if len(gt_l):
                pred_groups = torch.where(distances < 10, gt_groups[choices], pred_groups)
            self.gt_groups.append(gt_groups)
            self.pred_groups.append(pred_groups)

    @staticmethod
    def ap(tp, fp):
        # Inputs are cumulative counts divided by total GT. Integrate the
        # interpolated precision envelope at every positive recall step.
        precision = tp / (tp + fp).clamp_min(1e-9)
        envelope = precision.flip(0).cummax(0).values.flip(0)
        return (tp.diff(prepend=tp.new_zeros(1)) * envelope).sum()

    @staticmethod
    def f_score(tp, fp, threshold_idx=None):
        # F1 = 2 TP / (GT + TP + FP), with counts normalized by GT.
        f1 = 2. * tp / (1. + tp + fp)
        if not len(f1):
            return tp.new_zeros(())
        if threshold_idx is not None:
            return f1[min(threshold_idx, len(f1) - 1)]
        return f1.max()

    def accumulate(self):
        self.sap_results = {}
        self.sf_results = {}
        self.length_results = {}
        if not self.scores:
            raise ValueError('No batches were supplied to LineEvaluator.update()')
        index = torch.cat(self.scores).argsort(descending=True, stable=True)
        n_gt = max(1, sum(self.n_gt))
        for k in self.spa_metrics:
            positives = torch.cat(self.tp[k])[index]
            tp = positives.cumsum(0) / n_gt
            fp = torch.cat(self.fp[k])[index].cumsum(0) / n_gt
            self.sap_results[k] = self.ap(tp, fp).item() * 100
            self.sf_results[k.replace('sap', 'sf')] = self.f_score(tp, fp).item() * 100
            if k == 'sap10':
                self._group_metrics(index, positives)

        self.msap = sum(self.sap_results.values()) / len(self.sap_results)
        self.lap = self.msap

    def _group_metrics(self, index, positives):
        gt_groups = torch.cat(self.gt_groups)
        groups = torch.cat(self.pred_groups)[index]
        routes = torch.cat(self.routes)[index] if self.routes else None
        for i, name in enumerate(('short', 'medium', 'long')):
            n_gt = (gt_groups == i).sum()
            if not n_gt:
                continue
            mask = groups == i
            hits = positives[mask]
            tp = hits.cumsum(0) / n_gt
            fp = (1. - hits).cumsum(0) / n_gt
            self.length_results[f'sap10_{name}'] = self.ap(tp, fp).item() * 100
            if routes is not None and hits.any():
                # Table 6 uses the discrete routing decision, not mean soft gate.
                selected = routes[mask & positives.bool()]
                self.length_results[f'mamba_{name}'] = selected.float().mean().item()

    def summarize(self):
        print("\n" + "="*70)
        print("Validation Metrics:")
        print("="*70)

        sap_str = "  ".join([f'{k.upper()}: {v:.1f}' for k, v in self.sap_results.items()])
        print(f'{sap_str}  |  msAP: {self.msap:.1f}')

        sf_str = "  ".join([f'{k.upper()}: {v:.1f}' for k, v in self.sf_results.items()])
        print(sf_str)

        print(f'LAP: {self.lap:.1f}')
        print("  ".join(f'{k}: {v:.2f}' for k, v in self.length_results.items()))

        print("="*70 + "\n")

        return self.sap_results

    def get_results_dict(self):
        """Return all metrics as a dictionary for logging"""
        results = {}
        results.update(self.sap_results)
        results['msap'] = self.msap
        results['lap'] = self.lap
        results.update(self.sf_results)
        results.update(self.length_results)
        return results
