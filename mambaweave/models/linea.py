# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
import torch
from torch import nn

from .hgnetv2 import build_hgnetv2
from .hybrid_encoder import build_hybrid_encoder
from .decoder import build_decoder


class LINEA(nn.Module):
    """Multi-scale line detector with optional backbone feature refinement."""
    def __init__(self, backbone, encoder, decoder, afat=None):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder
        self.afat = afat

    def forward(self, samples, targets=None):
        """Map [B,3,H,W] images to logits and normalized [x1,y1,x2,y2] lines.

        MambaWeave also returns unweighted auxiliary losses in training and
        final-layer gate probabilities for routing analysis in evaluation.
        """
        features = self.backbone(samples)

        auxiliary = {}
        if self.afat is not None:
            features, auxiliary = self.afat(features)

        features = self.encoder(features)

        out = self.decoder(features, targets)
        out.update(auxiliary)
        return out

    def deploy(self):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self


class PostProcess(nn.Module):
    """Rescale normalized endpoint pairs to [x1, y1, x2, y2] in pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.deploy_mode = False

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """target_sizes contains one (width, height) pair per image."""
        out_logits, out_line = outputs['pred_logits'], outputs['pred_lines']

        scores = out_logits[..., 0].sigmoid()

        # convert to [x0, y0, x1, y1] format
        lines = out_line * target_sizes.repeat(1, 2).unsqueeze(1)

        if self.deploy_mode:
            return lines, scores

        results = [{'lines': l, 'scores': s} for s, l in zip(scores, lines)]

        return results

    def deploy(self):
        self.eval()
        self.deploy_mode = True
        return self

def build_linea(args):
    backbone = build_hgnetv2(args)
    encoder = build_hybrid_encoder(args)
    decoder = build_decoder(args)

    afat = None
    stage = getattr(args, 'afat_stage', None)
    if stage:
        from .paper_afat import AFAT
        afat = AFAT(args.in_channels_encoder, reduction=16, stage=stage)

    model = LINEA(backbone, encoder, decoder, afat=afat)
    postprocessors = PostProcess()

    return model, postprocessors
