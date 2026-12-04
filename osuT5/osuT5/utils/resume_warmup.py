"""A resumable warmup multiplier over an existing, globally numbered schedule."""
import math

from torch.optim.lr_scheduler import LRScheduler


class ResumeWarmupLR(LRScheduler):
    """Keep the original LR curve/clock while warming up at a saved frontier."""

    def __init__(self, scheduler, start_step, warmup_steps, start_factor):
        if (start_step < 0 or warmup_steps <= 0 or not math.isfinite(start_factor)
                or not 0 < start_factor <= 1):
            raise ValueError('Resume warmup requires a nonnegative origin, positive duration and factor in (0, 1]')
        # The wrapped scheduler is already initialized. Calling LRScheduler's
        # constructor here would advance or rescale it a second time.
        self.optimizer = scheduler.optimizer
        self.base_scheduler = scheduler
        self.start_step = int(start_step)
        self.warmup_steps = int(warmup_steps)
        self.start_factor = float(start_factor)
        self.base_lrs = [group.get('initial_lr', group['lr']) for group in self.optimizer.param_groups]
        self.last_epoch = scheduler.last_epoch
        self._step_count = 0
        self._unscaled_lrs = list(scheduler.get_last_lr())
        self._apply_multiplier()

    def _apply_multiplier(self):
        progress = (self.last_epoch - self.start_step) / self.warmup_steps
        factor = (1.0 if progress < 0 else
                  self.start_factor + (1 - self.start_factor) * min(1.0, progress))
        if len(self._unscaled_lrs) != len(self.optimizer.param_groups):
            raise ValueError('Resume warmup optimizer/scheduler group counts disagree')
        self._last_lr = [lr * factor for lr in self._unscaled_lrs]
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group['lr'] = lr

    def step(self):
        # LinearLR is recursive: it must see its unscaled previous LR, never
        # the warmup-adjusted value used by the preceding optimizer update.
        for group, lr in zip(self.optimizer.param_groups, self._unscaled_lrs):
            group['lr'] = lr
        self.base_scheduler.step()
        self.last_epoch = self.base_scheduler.last_epoch
        self._unscaled_lrs = list(self.base_scheduler.get_last_lr())
        self._step_count += 1
        self._apply_multiplier()

    def get_lr(self):
        return list(self._last_lr)

    def state_dict(self):
        return dict(resume_warmup_version=1, last_epoch=self.last_epoch,
            start_step=self.start_step, warmup_steps=self.warmup_steps,
            start_factor=self.start_factor, _step_count=self._step_count,
            _last_lr=list(self._last_lr),
            base_scheduler_state=self.base_scheduler.state_dict())

    def load_state_dict(self, state_dict):
        if 'resume_warmup_version' in state_dict:
            contract = (state_dict['start_step'], state_dict['warmup_steps'], state_dict['start_factor'])
            if (state_dict['resume_warmup_version'] != 1
                    or contract != (self.start_step, self.warmup_steps, self.start_factor)):
                raise ValueError('Saved resume-warmup contract differs from the launch configuration')
            state = state_dict['base_scheduler_state']
            if state['last_epoch'] != state_dict['last_epoch']:
                raise ValueError('Saved resume-warmup and base schedule clocks disagree')
            self._step_count = state_dict['_step_count']
        else:
            # First activation on an unchanged source checkpoint is intentional;
            # subsequent checkpoints contain the wrapper and its original clock.
            if state_dict['last_epoch'] != self.start_step:
                raise ValueError('First resume warmup must start at the source checkpoint step')
            state = state_dict
            self._step_count = 0
        self.base_scheduler.load_state_dict(state)
        self.last_epoch = self.base_scheduler.last_epoch
        self._unscaled_lrs = list(self.base_scheduler.get_last_lr())
        self._apply_multiplier()
