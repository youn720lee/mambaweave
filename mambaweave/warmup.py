# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
"""Linear learning rate warmup adapted from RT-DETR.
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""


class LinearWarmup:
    """Warm up each optimizer group from 1 / duration to its configured rate."""

    def __init__(self, lr_scheduler, warmup_duration):
        self.optimizer = lr_scheduler.optimizer
        self.warmup_end_values = [group['lr'] for group in self.optimizer.param_groups]
        self.warmup_duration = warmup_duration
        self.last_step = -1
        self.step()

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != 'optimizer'}

    def load_state_dict(self, state):
        self.last_step = state['last_step']
        self.warmup_duration = state['warmup_duration']
        self.warmup_end_values = state['warmup_end_values']

    def step(self):
        self.last_step += 1
        if self.finished():
            return
        factor = (self.last_step + 1) / self.warmup_duration
        for group, end in zip(self.optimizer.param_groups, self.warmup_end_values):
            group['lr'] = factor * end

    def finished(self):
        return self.last_step >= self.warmup_duration
