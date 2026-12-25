# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
"""Optimizer groups for the LINEA learning rate and weight decay rules."""

import re


def get_optim_params(cfg, model):
    """Assign each trainable parameter exactly once, preserving model order."""
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    seen = set()
    groups = []
    for rule in cfg:
        pattern = re.compile(rule['params'])
        names = [name for name in params if pattern.search(name)]
        overlap = seen.intersection(names)
        if overlap:
            raise ValueError(f'Overlapping optimizer groups for {sorted(overlap)}')
        groups.append({**rule, 'params': [params[name] for name in names]})
        seen.update(names)
    if len(seen) < len(params):
        groups.append({'params': [v for k, v in params.items() if k not in seen]})
    return groups
